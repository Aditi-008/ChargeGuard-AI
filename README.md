# 🛡️ ChargeGuard AI

### AI-Powered Chargeback Risk Detection & Decision Intelligence

> **Detect risk. Understand why. Take the right action.**

ChargeGuard AI is a defense-first machine learning application designed to help merchants identify potentially risky transactions **before they turn into costly chargebacks**.

Instead of returning only a probability score, ChargeGuard converts machine-learning predictions into an actionable business decision:

**LOW → APPROVE**  
**MEDIUM → VERIFY**  
**HIGH → HOLD**

The platform also provides explainable risk signals, model intelligence, and financial-impact analysis to help merchants understand **why a transaction is risky and what they should do next**.

---

# 🎯 Problem

Chargebacks create a difficult trade-off for merchants.

If merchants approve every transaction:

> They increase their exposure to fraud and chargeback losses.

If merchants block transactions too aggressively:

> Legitimate customers may be rejected, creating unnecessary friction and lost revenue.

A third problem is often overlooked:

> A machine-learning score alone does not explain what a business team should actually do.

ChargeGuard addresses all three.

### The system combines:

**Machine Learning + Risk Scoring + Explainability + Decision Intelligence**

to transform a raw transaction into an actionable risk decision.

---

# 💡 Our Solution

ChargeGuard analyzes transaction attributes and historical customer behaviour to estimate the probability of a chargeback.

The prediction is then transformed into three layers:

### 01 — Risk Score

Estimates the probability that a transaction belongs to the risky class.

### 02 — Risk Intelligence

Explains the important risk signals associated with the transaction.

### 03 — Business Decision

Converts the risk level into an operational action.

| Risk Level | Risk Score | Recommended Action |
|---|---:|---|
| 🟢 LOW | `< 30%` | **APPROVE** |
| 🟡 MEDIUM | `30% – 69.99%` | **VERIFY** |
| 🔴 HIGH | `≥ 70%` | **HOLD** |

This changes the workflow from:

> **"What is the risk?"**

to:

> **"What should the merchant do?"**

---

# 🧠 Machine Learning

ChargeGuard currently uses a **Random Forest classifier** to estimate transaction-level chargeback risk.

The model combines:

- Transaction attributes
- Customer history
- Refund behaviour
- Chargeback history
- Transaction velocity
- Device behaviour
- Address consistency

---

# 📊 Model Features

The model currently uses the following features:

| Feature | Description |
|---|---|
| `amount` | Transaction amount |
| `account_age_days` | Age of the customer account |
| `previous_orders` | Number of previous orders |
| `previous_refunds` | Historical refund count |
| `previous_chargebacks` | Historical chargeback count |
| `transactions_last_1h` | Transactions during the previous hour |
| `transactions_last_24h` | Transactions during the previous 24 hours |
| `device_change` | Whether the customer changed device |
| `billing_shipping_mismatch` | Whether billing and shipping information differ |

These features provide three major categories of information:

```text
Transaction Context
        +
Customer History
        +
Behavioural Signals
        ↓
Chargeback Risk

                    TRANSACTION
                         │
                         ▼
              ┌─────────────────────┐
              │ Transaction Features │
              └──────────┬──────────┘
                         │
                         ▼
              ┌─────────────────────┐
              │   Random Forest ML  │
              │       Model         │
              └──────────┬──────────┘
                         │
                         ▼
                Chargeback Probability
                         │
                         ▼
              ┌─────────────────────┐
              │   Risk Engine       │
              └──────────┬──────────┘
                         │
              ┌──────────┼──────────┐
              ▼          ▼          ▼
             LOW       MEDIUM      HIGH
              │          │          │
              ▼          ▼          ▼
           APPROVE     VERIFY      HOLD
                         │
                         ▼
               Explainable Signals
                         │
                         ▼
                 Merchant Decision
