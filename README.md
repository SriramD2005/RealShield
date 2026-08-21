# 🛡️ RealShield — Real-Time Fraud Detection Demo

A real-time fraud detection application built with **Python, LightGBM, FastAPI, and WebSockets**.

## Features

* Synthetic transaction data generation
* LightGBM-based fraud detection
* Rule-based fraud detection layer
* Real-time transaction stream simulation
* Real-time fraud scoring
* Risk-based transaction decisions
* Feature-level fraud explanations
* Live investigation/alert queue
* WebSocket-based real-time dashboard
* Alert resolution as confirmed fraud or false positive

## Tech Stack

* Python
* LightGBM
* Pandas
* NumPy
* Scikit-learn
* FastAPI
* Uvicorn
* WebSockets
* HTML
* CSS
* JavaScript

## Fraud Detection

The system combines a machine-learning model with deterministic fraud rules.

### Machine Learning Features

* Transaction amount
* Hour of day
* Day of week
* Spending deviation from account average
* Account age
* Time since last transaction
* Geographic velocity
* New device
* New payment method
* IP/billing country mismatch
* Billing/shipping mismatch
* Shared device with flagged accounts
* Shared IP with flagged accounts
* Currency
* Merchant category
* Payment channel

### Rules Layer

The rules layer detects high-risk patterns such as:

* Very high transaction amounts
* Impossible travel velocity
* Devices/IPs linked to multiple flagged accounts
* New accounts making large purchases

## Risk Decisions

| Risk Score    | Decision     |
| ------------- | ------------ |
| `< 0.25`      | APPROVE      |
| `0.25 – 0.44` | REVIEW       |
| `0.45 – 0.74` | STEP_UP_AUTH |
| `>= 0.75`     | BLOCK        |

## Architecture

```text
Synthetic Transactions
          │
          ▼
   LightGBM Model
          │
          ▼
     Rules Layer
          │
          ▼
    Risk Scoring
          │
          ▼
      FastAPI
          │
      WebSocket
          │
          ▼
   Live Dashboard
          │
          ├── Transaction Stream
          └── Investigation Queue
```

## Installation

```bash
pip install fastapi "uvicorn[standard]" lightgbm pandas numpy scikit-learn
```

## Run

```bash
python realshield_app.py
```

Open:

```text
http://localhost:8000
```

## Project Structure

```text
RealShield/
│
├── realshield_app.py
└── README.md
```

## How It Works

1. Generate synthetic legitimate and fraudulent transactions.
2. Train the LightGBM fraud detection model.
3. Start the FastAPI application.
4. Generate transactions continuously in the background.
5. Score each transaction using the ML model.
6. Apply deterministic fraud rules.
7. Combine the results into a final risk score.
8. Assign a transaction decision.
9. Broadcast the result through WebSockets.
10. Display the transaction and alerts on the live dashboard.
          │
          ▼
      FastAPI
