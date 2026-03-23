# ✈️ Flight Price Federated Learning System

A 3-server Federated Learning demo for flight price prediction (INR) using Flask + RandomForestRegressor. Each server runs independently; company servers pull a global model, retrain locally on private data, then submit back for FedAvg aggregation.

---

## Architecture

```
┌──────────────────────────────────────────────────────┐
│              MAIN SERVER (Port 8000)                 │
│  • Trains global model on Clean_Dataset.csv          │
│  • Hosts GET /main_model  (companies pull from here) │
│  • Receives POST /receive_model/<company>            │
│  • FedAvg: pools estimator trees from submissions    │
└────────────┬────────────────────────┬────────────────┘
             │  pull / push           │  pull / push
   ┌─────────▼──────────┐   ┌─────────▼──────────┐
   │  COMPANY 1 SERVER  │   │  COMPANY 2 SERVER  │
   │  Economy Airline   │   │  Business Airline  │
   │  Port 8001         │   │  Port 8002         │
   │  economy.csv       │   │  business.csv      │
   └────────────────────┘   └────────────────────┘
```

---

## Repo Structure

```
fl_servers/
├── render.yaml                  ← Render Blueprint (3 services)
├── requirements.txt             ← Shared Python deps (incl. gunicorn)
├── .gitignore
├── main_server/
│   ├── app.py
│   ├── preprocess.py
│   ├── data.csv                 ← Add manually (Clean_Dataset.csv renamed)
│   └── templates/index.html
├── company1_server/
│   ├── app.py
│   ├── preprocess.py
│   ├── economy.csv              ← Add manually
│   └── templates/index.html
└── company2_server/
    ├── app.py
    ├── preprocess.py
    ├── business.csv             ← Add manually
    └── templates/index.html
```

> **CSV files are NOT committed to Git** (they're large and in `.gitignore`).  
> Upload them to each Render service using a persistent disk or provide them via a download step in `build_command`. See [CSV Setup on Render](#csv-setup-on-render) below.

---

## Local Development

### 1. Clone & install

```bash
git clone https://github.com/<your-username>/fl-servers.git
cd fl-servers
pip install -r requirements.txt
```

### 2. Place CSV files

```
main_server/data.csv          ← Clean_Dataset.csv (renamed)
company1_server/economy.csv
company2_server/business.csv
```

### 3. Run all 3 servers

Open 3 terminals:

```bash
# Terminal 1
cd main_server && python app.py

# Terminal 2
cd company1_server && python app.py

# Terminal 3
cd company2_server && python app.py
```

Then open:
- Main Server   → http://localhost:8000
- Company 1     → http://localhost:8001
- Company 2     → http://localhost:8002

---

## Deploying to Render

### Step 1 — Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit — FL servers"
git remote add origin https://github.com/<your-username>/fl-servers.git
git push -u origin main
```

### Step 2 — Create services on Render

You can use the **Blueprint** (automated) or **manual** method.

#### Option A: Blueprint (render.yaml — recommended)

1. Go to [render.com](https://render.com) → **New → Blueprint**
2. Connect your GitHub repo
3. Render will detect `render.yaml` and create all 3 services automatically

#### Option B: Manual (one service at a time)

For each server, click **New → Web Service** on Render and fill in:

| Field            | Main Server                   | Company 1 Server              | Company 2 Server              |
|------------------|-------------------------------|-------------------------------|-------------------------------|
| **Root Dir**     | `main_server`                 | `company1_server`             | `company2_server`             |
| **Build Cmd**    | `pip install -r ../requirements.txt` | same                   | same                          |
| **Start Cmd**    | `gunicorn app:app --bind 0.0.0.0:$PORT --worker-class gthread --threads 4 --timeout 300` | same | same |
| **Plan**         | Free or Starter               | Free or Starter               | Free or Starter               |

### Step 3 — Set environment variables

After the **main server** is deployed and you have its public URL (e.g. `https://fl-main-server.onrender.com`):

1. Open **Company 1 service** on Render → **Environment**
2. Add: `MAIN_SERVER_URL` = `https://fl-main-server.onrender.com`
3. Repeat for **Company 2 service**

> The main server does **not** need `MAIN_SERVER_URL` — it is the source of truth.

### Step 4 — CSV Setup on Render

CSV files are too large to commit to Git. Two options:

#### Option A: Render Persistent Disk (recommended for Starter plan+)
1. Add a **Disk** to each service (Render dashboard → service → Disks)
2. Mount path: `/data`
3. Upload your CSV via the Render shell or an init script

#### Option B: Download on build
In each service's **Build Command**, append a download step:

```bash
pip install -r ../requirements.txt && \
wget -q "https://your-file-host.com/data.csv" -O data.csv
```

Replace the URL with wherever you've hosted the CSV (Google Drive direct link, S3, etc.).

---

## Environment Variables Reference

| Variable         | Server(s)              | Default             | Description                          |
|------------------|------------------------|---------------------|--------------------------------------|
| `PORT`           | All                    | 8000 / 8001 / 8002  | Auto-set by Render                   |
| `MAIN_SERVER_URL`| Company 1, Company 2   | `http://localhost:8000` | Public URL of the main server    |

---

## FL Workflow

```
1. Main server trains on Clean_Dataset.csv  →  main_model_v1.pkl
2. Company server pulls main_model via GET /main_model
3. Company evaluates on local data (Scenario A/B/C/D)
4. Company retrains local RandomForest on private data
5. Company submits via POST /receive_model/<company>
6. Main server FedAvgs: pools trees from both models → main_model_v2.pkl
7. Repeat from step 2
```

---

## API Endpoints

### Main Server
| Method | Endpoint                        | Description                        |
|--------|---------------------------------|------------------------------------|
| GET    | `/`                             | Dashboard UI                       |
| GET    | `/api/status`                   | JSON state                         |
| POST   | `/api/train_main`               | Trigger main model training        |
| GET    | `/main_model`                   | Download current global model .pkl |
| POST   | `/receive_model/<company>`      | Receive model from company server  |
| GET    | `/stream/<ch>`                  | SSE log stream                     |

### Company Servers (1 & 2)
| Method | Endpoint        | Description                              |
|--------|-----------------|------------------------------------------|
| GET    | `/`             | Dashboard UI                             |
| GET    | `/api/status`   | JSON state                               |
| POST   | `/api/run`      | Pull model, evaluate, retrain            |
| POST   | `/api/submit`   | Submit retrained model to main server    |
| GET    | `/model`        | Download retrained company model         |
| GET    | `/stream/<ch>`  | SSE log stream                           |

---

## Notes

- **gunicorn** is used instead of Flask's dev server on Render for stability
- `--worker-class gthread --threads 4` is required for SSE (Server-Sent Events) streaming to work correctly under gunicorn — do not use the default sync worker
- `--timeout 300` prevents worker timeouts during long training runs
- Model `.pkl` files and `splits/` are generated at runtime and are excluded from Git
