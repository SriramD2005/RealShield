"""
RealShield — Real-Time Fraud Detection Demo
=============================================
A single-file, self-contained fraud detection platform demo:
  1. Generates a balanced synthetic transaction dataset
  2. Trains a LightGBM fraud-scoring model (+ a lightweight rules layer)
  3. Simulates a live transaction stream (in-process, no external broker needed)
  4. Serves a live dashboard (WebSocket-driven) showing scored transactions,
     an alert queue, and per-transaction feature explanations

Run:
    pip install fastapi "uvicorn[standard]" lightgbm pandas numpy scikit-learn
    python realshield_app.py
Then open:  http://localhost:8000
"""

import asyncio
import json
import random
import time
import uuid
from datetime import datetime
from typing import List, Dict, Any

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import uvicorn

# ============================================================================
# 1. SYNTHETIC DATA GENERATION
# ============================================================================

NUMERIC_FEATURES = [
    "amount", "hour_of_day", "day_of_week", "amount_deviation_from_avg",
    "account_age_days", "time_since_last_txn_sec", "geo_velocity_kmh",
    "shared_device_with_flagged_accounts", "shared_ip_with_flagged_accounts",
]
BINARY_FEATURES = [
    "is_new_device", "ip_billing_country_mismatch",
    "is_new_payment_method", "billing_shipping_mismatch",
]
CATEGORICAL_FEATURES = ["currency", "merchant_category", "channel"]
ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

CURRENCIES = ["USD", "EUR", "GBP", "INR"]
MERCHANT_CATS = ["grocery", "electronics", "travel", "fashion", "food_delivery", "utilities", "entertainment"]
CHANNELS = ["card_present", "online", "ach"]


def _gen_legit(n: int, rng: np.random.RandomState) -> pd.DataFrame:
    return pd.DataFrame({
        "amount": np.round(rng.lognormal(3.5, 0.6, n), 2),
        "currency": rng.choice(CURRENCIES, n, p=[0.6, 0.15, 0.1, 0.15]),
        "merchant_category": rng.choice(MERCHANT_CATS, n, p=[0.25, 0.1, 0.05, 0.15, 0.2, 0.15, 0.1]),
        "channel": rng.choice(CHANNELS, n, p=[0.4, 0.5, 0.1]),
        "hour_of_day": rng.choice(range(7, 23), n),
        "day_of_week": rng.randint(0, 7, n),
        "amount_deviation_from_avg": np.round(rng.normal(0, 0.8, n), 2),
        "account_age_days": rng.randint(180, 3650, n),
        "time_since_last_txn_sec": rng.randint(3600, 604800, n),
        "is_new_device": rng.choice([0, 1], n, p=[0.92, 0.08]),
        "ip_billing_country_mismatch": rng.choice([0, 1], n, p=[0.95, 0.05]),
        "geo_velocity_kmh": np.round(np.abs(rng.normal(5, 15, n)), 1),
        "is_new_payment_method": rng.choice([0, 1], n, p=[0.9, 0.1]),
        "billing_shipping_mismatch": rng.choice([0, 1], n, p=[0.93, 0.07]),
        "shared_device_with_flagged_accounts": rng.choice([0, 1, 2], n, p=[0.92, 0.06, 0.02]),
        "shared_ip_with_flagged_accounts": rng.choice([0, 1, 2], n, p=[0.93, 0.05, 0.02]),
        "is_fraud": np.zeros(n, dtype=int),
    })


def _gen_fraud(n: int, rng: np.random.RandomState) -> pd.DataFrame:
    return pd.DataFrame({
        "amount": np.round(rng.lognormal(5.0, 1.0, n), 2),
        "currency": rng.choice(CURRENCIES, n, p=[0.5, 0.15, 0.15, 0.2]),
        "merchant_category": rng.choice(MERCHANT_CATS, n, p=[0.05, 0.35, 0.15, 0.2, 0.05, 0.05, 0.15]),
        "channel": rng.choice(CHANNELS, n, p=[0.1, 0.8, 0.1]),
        "hour_of_day": rng.choice(range(0, 24), n),
        "day_of_week": rng.randint(0, 7, n),
        "amount_deviation_from_avg": np.round(rng.normal(3.0, 1.5, n), 2),
        "account_age_days": rng.randint(0, 400, n),
        "time_since_last_txn_sec": rng.randint(0, 3600, n),
        "is_new_device": rng.choice([0, 1], n, p=[0.25, 0.75]),
        "ip_billing_country_mismatch": rng.choice([0, 1], n, p=[0.4, 0.6]),
        "geo_velocity_kmh": np.round(np.abs(rng.normal(400, 350, n)), 1),
        "is_new_payment_method": rng.choice([0, 1], n, p=[0.35, 0.65]),
        "billing_shipping_mismatch": rng.choice([0, 1], n, p=[0.5, 0.5]),
        "shared_device_with_flagged_accounts": rng.choice([0, 1, 2, 3], n, p=[0.4, 0.3, 0.2, 0.1]),
        "shared_ip_with_flagged_accounts": rng.choice([0, 1, 2, 3], n, p=[0.4, 0.3, 0.2, 0.1]),
        "is_fraud": np.ones(n, dtype=int),
    })


def generate_dataset(n_per_class: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    df = pd.concat([_gen_legit(n_per_class, rng), _gen_fraud(n_per_class, rng)], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    for c in CATEGORICAL_FEATURES:
        df[c] = df[c].astype("category")
    return df


def generate_one_transaction(rng: np.random.RandomState, force_fraud: bool = None) -> Dict[str, Any]:
    """Generate a single live transaction, randomly fraud or legit."""
    is_fraud = force_fraud if force_fraud is not None else (rng.random() < 0.18)
    row = (_gen_fraud(1, rng) if is_fraud else _gen_legit(1, rng)).iloc[0].to_dict()
    row["transaction_id"] = f"TXN{rng.randint(100000, 999999)}"
    row["timestamp"] = datetime.now().strftime("%H:%M:%S")
    row["_true_label"] = int(is_fraud)
    return row


# ============================================================================
# 2. MODEL TRAINING
# ============================================================================

def train_model():
    df = generate_dataset(n_per_class=500)
    X = df[ALL_FEATURES]
    y = df["is_fraud"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    train_set = lgb.Dataset(X_train, label=y_train, categorical_feature=CATEGORICAL_FEATURES, free_raw_data=False)
    val_set = lgb.Dataset(X_test, label=y_test, categorical_feature=CATEGORICAL_FEATURES, reference=train_set, free_raw_data=False)

    params = {
        "objective": "binary",
        "metric": "auc",
        "is_unbalance": True,
        "verbosity": -1,
        "num_leaves": 15,
        "learning_rate": 0.08,
        "min_data_in_leaf": 10,
    }
    model = lgb.train(
        params, train_set, num_boost_round=150,
        valid_sets=[val_set],
        callbacks=[lgb.early_stopping(15, verbose=False), lgb.log_evaluation(0)],
    )
    preds = model.predict(X_test)
    auc = float(((preds > 0.5).astype(int) == y_test).mean())
    print(f"[startup] Model trained. Test accuracy @0.5 threshold: {auc:.3f}")
    return model


MODEL = train_model()
CAT_MAPS = None  # lightgbm handles pandas 'category' dtype natively


# ============================================================================
# 3. RULES LAYER + SCORING
# ============================================================================

def apply_rules(txn: Dict[str, Any]) -> List[str]:
    """Deterministic, explainable hard-flag rules. Returns list of triggered rule names."""
    fired = []
    if txn["amount"] > 3000:
        fired.append("Very high transaction amount (>$3,000)")
    if txn["geo_velocity_kmh"] > 900:
        fired.append("Impossible travel velocity")
    if txn["shared_device_with_flagged_accounts"] >= 3 or txn["shared_ip_with_flagged_accounts"] >= 3:
        fired.append("Device/IP linked to multiple flagged accounts")
    if txn["account_age_days"] < 3 and txn["amount"] > 500:
        fired.append("New account making a large purchase")
    return fired


FEATURE_LABELS = {
    "amount": "Transaction amount",
    "hour_of_day": "Hour of day",
    "day_of_week": "Day of week",
    "amount_deviation_from_avg": "Spend deviation from account average",
    "account_age_days": "Account age",
    "time_since_last_txn_sec": "Time since last transaction",
    "geo_velocity_kmh": "Geo-velocity (impossible travel)",
    "shared_device_with_flagged_accounts": "Device shared with flagged accounts",
    "shared_ip_with_flagged_accounts": "IP shared with flagged accounts",
    "is_new_device": "New/unrecognized device",
    "ip_billing_country_mismatch": "IP vs billing country mismatch",
    "is_new_payment_method": "New payment method",
    "billing_shipping_mismatch": "Billing/shipping address mismatch",
    "currency": "Currency",
    "merchant_category": "Merchant category",
    "channel": "Payment channel",
}


def score_transaction(txn: Dict[str, Any]) -> Dict[str, Any]:
    row = {k: txn[k] for k in ALL_FEATURES}
    X = pd.DataFrame([row])
    for c in CATEGORICAL_FEATURES:
        X[c] = X[c].astype("category")

    ml_score = float(MODEL.predict(X)[0])
    rules_fired = apply_rules(txn)
    rules_boost = 0.12 * len(rules_fired)
    fused_score = min(1.0, ml_score * (1 - 0.15 * len(rules_fired)) + rules_boost + (0.2 if rules_fired else 0))
    fused_score = max(ml_score, fused_score) if rules_fired else ml_score
    fused_score = round(min(fused_score, 0.99) if rules_fired else ml_score, 4)

    # feature contribution via LightGBM's native contribution output
    contrib = MODEL.predict(X, pred_contrib=True)[0]
    feat_names = list(X.columns)
    contribs = list(zip(feat_names, contrib[:-1]))  # last value is the base/bias term
    contribs.sort(key=lambda t: abs(t[1]), reverse=True)
    top_reasons = []
    for name, val in contribs[:4]:
        if abs(val) < 1e-4:
            continue
        direction = "increased" if val > 0 else "decreased"
        top_reasons.append(f"{FEATURE_LABELS.get(name, name)} {direction} risk (value: {row[name]})")

    if fused_score >= 0.75:
        decision = "BLOCK"
    elif fused_score >= 0.45:
        decision = "STEP_UP_AUTH"
    elif fused_score >= 0.25:
        decision = "REVIEW"
    else:
        decision = "APPROVE"

    return {
        "ml_score": round(ml_score, 4),
        "fused_score": fused_score,
        "decision": decision,
        "rules_fired": rules_fired,
        "top_reasons": top_reasons,
    }


# ============================================================================
# 4. FASTAPI APP + LIVE STREAM SIMULATION
# ============================================================================

app = FastAPI(title="RealShield Fraud Detection")

ALERTS: List[Dict[str, Any]] = []          # in-memory alert queue (REVIEW/BLOCK/STEP_UP)
RECENT_TXNS: List[Dict[str, Any]] = []      # rolling feed of all scored transactions
MAX_RECENT = 200


class ConnectionManager:
    def __init__(self):
        self.active: List[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket):
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast(self, message: Dict[str, Any]):
        dead = []
        for ws in self.active:
            try:
                await ws.send_text(json.dumps(message))
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


manager = ConnectionManager()
_stream_rng = np.random.RandomState(int(time.time()))


async def transaction_stream_loop():
    """Background task: generates a transaction every ~1-2s, scores it, broadcasts it."""
    while True:
        await asyncio.sleep(random.uniform(0.8, 2.2))
        txn = generate_one_transaction(_stream_rng)
        result = score_transaction(txn)

        record = {
            "id": txn["transaction_id"],
            "timestamp": txn["timestamp"],
            "amount": round(float(txn["amount"]), 2),
            "currency": str(txn["currency"]),
            "merchant_category": str(txn["merchant_category"]),
            "channel": str(txn["channel"]),
            "true_label": txn["_true_label"],
            **result,
        }

        RECENT_TXNS.insert(0, record)
        del RECENT_TXNS[MAX_RECENT:]

        if result["decision"] in ("REVIEW", "STEP_UP_AUTH", "BLOCK"):
            record["status"] = "open"
            ALERTS.insert(0, record)
            del ALERTS[100:]

        await manager.broadcast({"type": "transaction", "data": record})


@app.on_event("startup")
async def on_startup():
    asyncio.create_task(transaction_stream_loop())


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        # send current alert queue snapshot on connect
        await websocket.send_text(json.dumps({"type": "snapshot", "alerts": ALERTS[:30], "recent": RECENT_TXNS[:30]}))
        while True:
            await websocket.receive_text()  # keep-alive / ignore inbound
    except WebSocketDisconnect:
        manager.disconnect(websocket)


@app.post("/api/resolve/{txn_id}")
async def resolve_alert(txn_id: str, outcome: str):
    for a in ALERTS:
        if a["id"] == txn_id:
            a["status"] = outcome  # "confirmed_fraud" | "false_positive"
            await manager.broadcast({"type": "resolved", "id": txn_id, "status": outcome})
            return {"ok": True}
    return {"ok": False, "error": "not found"}


@app.get("/api/alerts")
async def get_alerts():
    return ALERTS


# ============================================================================
# 5. FRONTEND (single embedded HTML page)
# ============================================================================

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>RealShield — Live Fraud Monitoring</title>
<style>
  :root {
    --navy: #1E2761; --navy-dark: #141B45; --ice: #CADCFC;
    --coral: #F96167; --green: #3FC98B; --muted: #5B6584; --bg: #F5F7FC;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, Calibri, Arial, sans-serif; background: var(--bg); color: var(--navy); }
  header { background: var(--navy); color: white; padding: 18px 28px; display: flex; align-items: center; justify-content: space-between; }
  header h1 { margin: 0; font-size: 20px; letter-spacing: 0.5px; }
  header .status { font-size: 12px; color: var(--ice); }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: var(--green); margin-right: 6px; }
  main { display: grid; grid-template-columns: 1.4fr 1fr; gap: 20px; padding: 20px 28px; }
  .panel { background: white; border-radius: 12px; padding: 18px; box-shadow: 0 1px 4px rgba(20,27,69,0.08); }
  .panel h2 { margin: 0 0 12px; font-size: 15px; color: var(--navy); }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th { text-align: left; color: var(--muted); font-weight: 600; padding: 6px 8px; border-bottom: 1px solid #E4E8F5; font-size: 11px; text-transform: uppercase; }
  td { padding: 8px; border-bottom: 1px solid #F0F2FA; vertical-align: top; }
  .badge { padding: 3px 9px; border-radius: 20px; font-size: 11px; font-weight: 700; color: white; display: inline-block; }
  .APPROVE { background: var(--green); }
  .REVIEW { background: #F5A623; }
  .STEP_UP_AUTH { background: #4A90D9; }
  .BLOCK { background: var(--coral); }
  .score { font-weight: 700; }
  .reasons { font-size: 11.5px; color: var(--muted); }
  .reasons li { margin-bottom: 2px; }
  .stats { display: flex; gap: 14px; margin-bottom: 16px; }
  .stat { flex: 1; background: var(--bg); border-radius: 10px; padding: 12px; text-align: center; }
  .stat .num { font-size: 24px; font-weight: 700; color: var(--navy); }
  .stat .lbl { font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }
  .alert-row { border-radius: 8px; margin-bottom: 8px; padding: 10px; background: var(--bg); }
  .alert-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }
  .alert-id { font-weight: 700; font-size: 13px; }
  .actions button { font-size: 11px; padding: 4px 10px; border-radius: 6px; border: none; cursor: pointer; margin-right: 6px; font-weight: 600; }
  .btn-confirm { background: var(--coral); color: white; }
  .btn-fp { background: #E4E8F5; color: var(--navy); }
  .resolved { opacity: 0.45; }
  .empty { color: var(--muted); font-size: 12.5px; padding: 20px; text-align: center; }
</style>
</head>
<body>

<header>
  <h1>🛡 RealShield — Live Fraud Monitoring</h1>
  <div class="status"><span class="dot"></span><span id="conn-status">Connecting…</span></div>
</header>

<main>
  <div class="panel">
    <h2>Live Transaction Stream</h2>
    <div class="stats">
      <div class="stat"><div class="num" id="stat-total">0</div><div class="lbl">Scored</div></div>
      <div class="stat"><div class="num" id="stat-alerts">0</div><div class="lbl">Alerts Raised</div></div>
      <div class="stat"><div class="num" id="stat-blocked">0</div><div class="lbl">Blocked</div></div>
    </div>
    <table>
      <thead><tr><th>Time</th><th>Txn</th><th>Amount</th><th>Score</th><th>Decision</th><th>Top Reason</th></tr></thead>
      <tbody id="txn-body"></tbody>
    </table>
  </div>

  <div class="panel">
    <h2>Investigation Queue</h2>
    <div id="alert-list"><div class="empty">No alerts yet — waiting for risky transactions…</div></div>
  </div>
</main>

<script>
const txnBody = document.getElementById('txn-body');
const alertList = document.getElementById('alert-list');
const connStatus = document.getElementById('conn-status');
let total = 0, alertsCount = 0, blockedCount = 0;

function fmtMoney(v, cur) { return cur + ' ' + v.toFixed(2); }

function decisionBadge(d) {
  return `<span class="badge ${d}">${d.replace('_',' ')}</span>`;
}

function renderTxnRow(r) {
  const reason = (r.top_reasons && r.top_reasons[0]) ? r.top_reasons[0] : (r.rules_fired[0] || '—');
  const row = document.createElement('tr');
  row.innerHTML = `
    <td>${r.timestamp}</td>
    <td>${r.id}</td>
    <td>${fmtMoney(r.amount, r.currency)}</td>
    <td class="score">${r.fused_score.toFixed(2)}</td>
    <td>${decisionBadge(r.decision)}</td>
    <td class="reasons">${reason}</td>`;
  txnBody.prepend(row);
  while (txnBody.children.length > 25) txnBody.removeChild(txnBody.lastChild);
}

function renderAlert(a) {
  const existing = document.getElementById('alert-' + a.id);
  const resolvedClass = (a.status && a.status !== 'open') ? 'resolved' : '';
  const reasonsHtml = (a.top_reasons || []).slice(0,4).map(r => `<li>${r}</li>`).join('');
  const rulesHtml = (a.rules_fired || []).map(r => `<li>⚠ ${r}</li>`).join('');
  const html = `
    <div class="alert-row ${resolvedClass}" id="alert-${a.id}">
      <div class="alert-top">
        <span class="alert-id">${a.id} · ${fmtMoney(a.amount, a.currency)}</span>
        ${decisionBadge(a.decision)}
      </div>
      <div style="font-size:11px;color:var(--muted);margin-bottom:6px;">${a.merchant_category} · ${a.channel} · score ${a.fused_score.toFixed(2)}</div>
      <ul class="reasons">${rulesHtml}${reasonsHtml}</ul>
      <div class="actions" style="margin-top:6px;">
        <button class="btn-confirm" onclick="resolveAlert('${a.id}','confirmed_fraud')">Confirm Fraud</button>
        <button class="btn-fp" onclick="resolveAlert('${a.id}','false_positive')">Mark False Positive</button>
      </div>
    </div>`;
  if (existing) {
    existing.outerHTML = html;
  } else {
    if (alertList.querySelector('.empty')) alertList.innerHTML = '';
    alertList.insertAdjacentHTML('afterbegin', html);
    while (alertList.children.length > 20) alertList.removeChild(alertList.lastChild);
  }
}

async function resolveAlert(id, outcome) {
  await fetch(`/api/resolve/${id}?outcome=${outcome}`, { method: 'POST' });
}

function updateStats() {
  document.getElementById('stat-total').textContent = total;
  document.getElementById('stat-alerts').textContent = alertsCount;
  document.getElementById('stat-blocked').textContent = blockedCount;
}

function connect() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(`${proto}://${location.host}/ws`);

  ws.onopen = () => { connStatus.textContent = 'Live'; };
  ws.onclose = () => { connStatus.textContent = 'Disconnected — retrying…'; setTimeout(connect, 1500); };

  ws.onmessage = (evt) => {
    const msg = JSON.parse(evt.data);
    if (msg.type === 'snapshot') {
      msg.recent.slice().reverse().forEach(renderTxnRow);
      total = msg.recent.length;
      msg.alerts.forEach(renderAlert);
      alertsCount = msg.alerts.length;
      blockedCount = msg.alerts.filter(a => a.decision === 'BLOCK').length;
      updateStats();
    } else if (msg.type === 'transaction') {
      const r = msg.data;
      total += 1;
      renderTxnRow(r);
      if (['REVIEW','STEP_UP_AUTH','BLOCK'].includes(r.decision)) {
        alertsCount += 1;
        if (r.decision === 'BLOCK') blockedCount += 1;
        renderAlert(r);
      }
      updateStats();
    } else if (msg.type === 'resolved') {
      const el = document.getElementById('alert-' + msg.id);
      if (el) el.classList.add('resolved');
    }
  };
}
connect();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE


# ============================================================================
# 6. ENTRYPOINT
# ============================================================================

if __name__ == "__main__":
    print("Starting RealShield on http://localhost:8000  (Ctrl+C to stop)")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")