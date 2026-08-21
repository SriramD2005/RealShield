# 🛡️ RealShield — Real-Time Fraud Detection Demo

RealShield is a **real-time fraud detection platform demo** built with Python, LightGBM, FastAPI, and WebSockets.

The application generates synthetic financial transactions, trains a machine-learning fraud detection model, combines ML predictions with deterministic fraud rules, and streams scored transactions to a live web dashboard.

## 🚀 Features

* Generate a balanced synthetic transaction dataset
* Train a **LightGBM binary classification model**
* Combine ML predictions with an explainable **rules-based fraud detection layer**
* Simulate a live transaction stream without an external message broker
* Score transactions in real time
* Classify transactions into:

  * `APPROVE`
  * `REVIEW`
  * `STEP_UP_AUTH`
  * `BLOCK`
* Provide feature-level explanations for fraud scores
* Maintain a live investigation/alert queue
* Resolve alerts as:

  * Confirmed fraud
  * False positive
* Real-time dashboard using **WebSockets**
* Everything runs from a **single Python file**

## 🏗️ Architecture

```text
                 ┌─────────────────────┐
                 │ Synthetic Generator │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │   LightGBM Model    │
                 │   Fraud Prediction  │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │    Rules Layer      │
                 │ Explainable Checks  │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │   Risk Scoring      │
                 │ ML + Rules Fusion   │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │    FastAPI Server   │
                 └──────────┬──────────┘
                            │
                       WebSocket
                            │
                            ▼
                 ┌─────────────────────┐
                 │   Live Dashboard    │
                 │ Transactions/Alerts │
                 └─────────────────────┘
```

## 🧠 Fraud Detection

The system uses two layers for fraud detection.

### 1. Machine Learning Model

A **LightGBM binary classification model** is trained on synthetic legitimate and fraudulent transactions.

The model considers features such as:

* Transaction amount
* Hour of day
* Day of week
* Spending deviation
* Account age
* Time since previous transaction
* Geographic velocity
* New device
* New payment method
* IP/billing country mismatch
* Billing/shipping mismatch
* Shared devices
* Shared IP addresses
* Currency
* Merchant category
* Payment channel

### 2. Rules Layer

The application also applies deterministic fraud rules for highly suspicious transactions.

Examples include:

* Very high transaction amount
* Impossible travel velocity
* Device/IP linked to multiple flagged accounts
* New account making a large purchase

The ML score and triggered rules are combined to produce the final risk score.

## 🎯 Risk Decisions

| Risk Score    | Decision       |
| ------------- | -------------- |
| `< 0.25`      | `APPROVE`      |
| `0.25 – 0.44` | `REVIEW`       |
| `0.45 – 0.74` | `STEP_UP_AUTH` |
| `>= 0.75`     | `BLOCK`        |

## 📊 Dashboard

The application provides a live dashboard displaying:

* Real-time transaction stream
* Transaction amount and currency
* Fraud risk score
* Current decision
* Top fraud reasons
* Number of transactions scored
* Number of alerts
* Number of blocked transactions
* Investigation queue

Alerts can be manually resolved as either **Confirmed Fraud** or **False Positive**.

## 🛠️ Tech Stack

* **Python**
* **LightGBM** — Machine learning fraud classifier
* **Pandas** — Data processing
* **NumPy** — Numerical computation
* **Scikit-learn** — Dataset splitting
* **FastAPI** — Backend/API server
* **WebSockets** — Real-time transaction streaming
* **Uvicorn** — ASGI server
* **HTML/CSS/JavaScript** — Embedded frontend dashboard

## 📦 Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

Install the dependencies:

```bash
pip install fastapi "uvicorn[standard]" lightgbm pandas numpy scikit-learn
```

## ▶️ Running the Application

Run:

```bash
python realshield_app.py
```

The application will start on:

```text
http://localhost:8000
```

Open the URL in your browser to access the live fraud monitoring dashboard.

## 🔄 How It Works

When the application starts:

1. A synthetic dataset containing legitimate and fraudulent transactions is generated.
2. A LightGBM fraud detection model is trained.
3. The FastAPI server starts.
4. A background task begins generating transactions every ~1–2 seconds.
5. Each transaction is passed through the ML model.
6. The deterministic rules layer checks for high-risk patterns.
7. The ML score and rules are combined into a final risk score.
8. The transaction receives a decision.
9. The result is broadcast to connected dashboard clients using WebSockets.
10. Suspicious transactions are added to the investigation queue.

## 🔍 Explainability

RealShield provides explanations for individual fraud predictions using LightGBM's feature contribution output.

The dashboard displays the most influential features contributing to the transaction's risk score, helping an investigator understand **why a transaction was considered suspicious**.

## 📁 Project Structure

```text
RealShield/
│
├── realshield_app.py
└── README.md
```

The application is intentionally implemented as a **single-file demo**, including the backend, ML pipeline, fraud rules, WebSocket handling, and frontend dashboard.

## ⚠️ Disclaimer

This project is a **demonstration/educational system** using synthetically generated transaction data.

It is not intended for production financial fraud detection. Real-world fraud detection systems require production-grade data pipelines, model monitoring, security controls, authentication, persistent storage, compliance requirements, and extensive validation on real transaction data.

## 📌 Future Improvements

Potential improvements include:

* Kafka-based transaction streaming
* Redis for real-time state and caching
* PostgreSQL/MySQL for persistent transaction storage
* Authentication and role-based access control
* Model monitoring and drift detection
* More advanced anomaly detection
* Historical fraud analytics
* Docker deployment
* Cloud deployment
* Automated model retraining
* Production-grade logging and observability

## 👨‍💻 Author

**Sri Ram**

Backend-focused developer interested in:

* Java & Spring Boot
* Python
* Machine Learning
* System Design
* DSA
* Real-time backend systems
abc def ghi jkl mno pqr stu
