# ============================================================
# company1_server/app.py — Economy Airline · Port 8001
#
# Local dataset : economy.csv (540K economy flight records)
# Task          : Regression — predict ticket price (INR)
# Algorithm     : RandomForestRegressor (100 trees)
# Metrics       : RMSE, MAE, R²
# ============================================================
from flask import Flask, render_template, Response, jsonify, send_file, request
import threading, queue, os, json, joblib
import pandas as pd
import numpy as np
import requests as req
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from preprocess import preprocess_raw, FEATURE_COLS

app  = Flask(__name__,
             template_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates'),
             static_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static'))
BASE = os.path.dirname(os.path.abspath(__file__))

# --- Render / production: use env vars -----------------------
PORT = int(os.environ.get("PORT", 8001))
MAIN_SERVER_URL = os.environ.get("MAIN_SERVER_URL", "http://localhost:8000")

def P(*parts): return os.path.join(BASE, *parts)

state = {
    "deployed":       False,
    "retrained":      False,
    "submitted":      False,
    "submit_count":   0,
    "retrain_count":  0,
    "main_ver_pulled": None,
    "main_rmse":       None,
    "acc_initial":     None, "acc_extended": None,
    "scenario":        None,
    "initial_n": 200, "extended_n": 500,
    "c1_rmse": None, "c1_mae": None, "c1_r2": None,
    "running": {},
}

_queues: dict = {}
_lock = threading.Lock()

def _q(ch):
    with _lock:
        if ch not in _queues: _queues[ch] = queue.Queue()
        return _queues[ch]

def reset_q(ch):
    with _lock: _queues[ch] = queue.Queue()

def log(ch, msg, kind="info"): _q(ch).put(json.dumps({"msg": msg, "kind": kind}))
def log_end(ch):
    _q(ch).put(json.dumps({"msg": "__DONE__", "kind": "done"}))
    state["running"][ch] = False

@app.route("/stream/<ch>")
def stream(ch):
    def gen():
        q = _q(ch)
        while True:
            try:
                item = q.get(timeout=25)
                yield f"data: {item}\n\n"
                if json.loads(item).get("msg") == "__DONE__": break
            except queue.Empty:
                yield 'data: {"msg":"__PING__","kind":"ping"}\n\n'
    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.route("/api/status")
def api_status(): return jsonify(state)

@app.route("/model")
def serve_model():
    p = P("models", "company_1_v2.pkl")
    if not os.path.exists(p): return jsonify({"error": "not retrained yet"}), 404
    return send_file(p, as_attachment=True, download_name="company_1_v2.pkl")

def reg_metrics(y_true, y_pred):
    rmse = round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2)
    mae  = round(float(mean_absolute_error(y_true, y_pred)), 2)
    r2   = round(float(r2_score(y_true, y_pred)), 4)
    return rmse, mae, r2

@app.route("/api/run", methods=["POST"])
def run_company1():
    if state["running"].get("c1"): return jsonify({"status": "already_running"}), 409

    body = request.get_json(silent=True) or {}
    initial_n  = int(body.get("initial_n",  200))
    extended_n = int(body.get("extended_n", 500))
    state["initial_n"]  = initial_n
    state["extended_n"] = extended_n

    def run():
        ch = "c1"; reset_q(ch); state["running"][ch] = True
        state.update(deployed=False, retrained=False, submitted=False,
                     acc_initial=None, acc_extended=None, scenario=None)
        try:
            # Pull current model from main server
            log(ch, "Pulling current model from Main Server ...", "info")
            log(ch, f"   GET {MAIN_SERVER_URL}/main_model", "data")
            try:
                r = req.get(f"{MAIN_SERVER_URL}/main_model", timeout=15)
                if r.status_code != 200:
                    log(ch, f"   ERROR: Main server returned {r.status_code}", "error")
                    log_end(ch); return
            except req.exceptions.ConnectionError:
                log(ch, f"   ERROR: Cannot reach {MAIN_SERVER_URL}", "error")
                log_end(ch); return

            os.makedirs(P("models"), exist_ok=True)
            with open(P("models", "main_model.pkl"), "wb") as f: f.write(r.content)

            try:
                ms = req.get(f"{MAIN_SERVER_URL}/api/status", timeout=5).json()
                pulled_ver = ms.get("model_version", 1)
                state["main_ver_pulled"] = pulled_ver
                base_rmse = ms.get("main_rmse") or 9999
                state["main_rmse"] = base_rmse
            except Exception:
                pulled_ver = 1; base_rmse = 9999

            log(ch, f"   200 OK  main_model_v{pulled_ver}.pkl ({len(r.content)//1024} KB)", "success")
            model = joblib.load(P("models", "main_model.pkl"))
            state["deployed"] = True

            # Load economy.csv
            eco_path = P("economy.csv")
            if not os.path.exists(eco_path):
                log(ch, "ERROR: economy.csv not found in company1_server/", "error")
                log_end(ch); return

            log(ch, "Loading economy.csv ...", "info")
            raw = pd.read_csv(eco_path)
            log(ch, f"   Raw rows: {len(raw):,}", "data")

            log(ch, "Preprocessing economy data ...", "info")
            df = preprocess_raw(raw, flight_class="Economy")
            log(ch, f"   Clean rows: {len(df):,}  avg price: Rs.{df['price'].mean():,.0f}", "data")

            # Sample for speed
            SAMPLE = 60_000
            if len(df) > SAMPLE:
                df = df.sample(SAMPLE, random_state=42)
                log(ch, f"   Sampled {SAMPLE:,} rows for training speed.", "data")

            Xtr, Xte, ytr, yte = train_test_split(
                df[FEATURE_COLS], df["price"], test_size=0.20, random_state=42)
            log(ch, f"   Train: {len(Xtr):,}  Test: {len(Xte):,}", "data")

            init_n = min(initial_n, len(Xte))
            ext_n  = min(extended_n, len(Xte))

            log(ch, f"Initial test ({init_n} samples) on v{pulled_ver} model ...", "info")
            yp_init = model.predict(Xte.iloc[:init_n])
            rmse_init = round(float(np.sqrt(mean_squared_error(yte.iloc[:init_n], yp_init))), 2)
            state["acc_initial"] = rmse_init
            log(ch, f"   RMSE({init_n})=Rs.{rmse_init:,.2f}  baseline=Rs.{base_rmse:,.2f}", "metric")

            if rmse_init > base_rmse * 1.10:
                state["scenario"] = "A"
                log(ch, "Scenario A — RMSE elevated. Retraining immediately.", "warn")
            else:
                log(ch, f"Scenario B — stable. Extended test ({ext_n} samples) ...", "info")
                yp_ext = model.predict(Xte.iloc[:ext_n])
                rmse_ext = round(float(np.sqrt(mean_squared_error(yte.iloc[:ext_n], yp_ext))), 2)
                state["acc_extended"] = rmse_ext
                log(ch, f"   RMSE({ext_n})=Rs.{rmse_ext:,.2f}", "metric")
                if rmse_ext > rmse_init * 1.05:
                    state["scenario"] = "B-degraded"
                    log(ch, f"Degraded at {ext_n} — retraining.", "warn")
                else:
                    state["scenario"] = "B-stable"
                    log(ch, "Stable — retraining per protocol.", "info")

            log(ch, "Retraining RandomForestRegressor on economy data ...", "info")
            c1v2 = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            c1v2.fit(Xtr, ytr)

            yp  = c1v2.predict(Xte)
            rmse, mae, r2 = reg_metrics(yte, yp)
            log(ch, f"── company_1_v2 eval ({len(Xte):,} samples) ──", "divider")
            log(ch, f"   RMSE   : Rs.{rmse:,.2f}", "metric")
            log(ch, f"   MAE    : Rs.{mae:,.2f}",  "metric")
            log(ch, f"   R2     : {r2}",            "metric")

            joblib.dump(c1v2, P("models", "company_1_v2.pkl"))
            state["retrain_count"] += 1
            state.update(retrained=True, c1_rmse=rmse, c1_mae=mae, c1_r2=r2)
            log(ch, f"company_1_v2.pkl saved. Ready to submit (retrain #{state['retrain_count']}).", "success")

        except Exception as e:
            import traceback
            log(ch, f"ERROR: {e}", "error")
            log(ch, traceback.format_exc(), "error")
        log_end(ch)
    threading.Thread(target=run, daemon=True).start()
    return jsonify({"status": "started"})

@app.route("/api/submit", methods=["POST"])
def submit_model():
    if state["running"].get("submit"): return jsonify({"status": "already_running"}), 409
    if not state["retrained"]:
        return jsonify({"error": "Retrain first before submitting"}), 400

    def run():
        ch = "submit"; reset_q(ch); state["running"][ch] = True
        try:
            model_path = P("models", "company_1_v2.pkl")
            log(ch, "Submitting company_1_v2 to Main Server ...", "info")
            log(ch, f"   POST {MAIN_SERVER_URL}/receive_model/company1", "data")
            with open(model_path, "rb") as f: model_bytes = f.read()
            try:
                r = req.post(f"{MAIN_SERVER_URL}/receive_model/company1",
                             data=model_bytes,
                             headers={"Content-Type": "application/octet-stream"},
                             timeout=30)
                if r.status_code == 200:
                    resp = r.json()
                    log(ch, f"   200 OK  {resp.get('size_kb','?')} KB received", "success")
                    state["submit_count"] += 1
                    state["submitted"] = True
                    log(ch, f"Submission #{state['submit_count']} sent. Main server upgrading model...", "success")
                    log(ch, "   You can retrain and submit again anytime.", "data")
                    state["retrained"] = False
                else:
                    log(ch, f"   ERROR: Main server returned {r.status_code}: {r.text}", "error")
            except req.exceptions.ConnectionError:
                log(ch, "   ERROR: Cannot reach main server.", "error")
        except Exception as e:
            import traceback
            log(ch, f"ERROR: {e}", "error")
            log(ch, traceback.format_exc(), "error")
        log_end(ch)
    threading.Thread(target=run, daemon=True).start()
    return jsonify({"status": "started"})

@app.route("/")
def index(): return render_template("index.html")

if __name__ == "__main__":
    os.makedirs(P("models"), exist_ok=True)
    print(f"\n  [ECONOMY AIRLINE SERVER] http://0.0.0.0:{PORT}\n")
    app.run(host="0.0.0.0", port=PORT, debug=False, threaded=True)
