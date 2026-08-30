# 🛡️ ChargeGuard AI

### AI-Powered Chargeback Risk Intelligence & Transaction Decision Engine

> **Detect risk. Explain the decision. Protect merchant revenue.**

ChargeGuard AI is a machine-learning-powered transaction risk assessment system designed to help merchants identify potentially risky transactions before they result in chargebacks or financial loss.

Instead of providing only a binary **fraud / not-fraud** prediction, ChargeGuard converts transaction-level behavioral signals into an actionable risk decision:

**LOW → APPROVE**  
**MEDIUM → VERIFY**  
**HIGH → HOLD**

The system combines a trained **Random Forest classifier**, transaction-level risk scoring, explainable risk signals, feature importance analysis, and a real-time web dashboard.

---

## 🚀 Why ChargeGuard?

Chargebacks create a difficult problem for merchants:

A transaction may look legitimate at checkout but later result in:

- Customer disputes
- Refund-related losses
- Chargeback fees
- Operational investigation costs
- Revenue leakage
- Increased payment risk
- False-positive customer friction

A simple fraud classifier is often not enough.

A business needs to know:

> **"How risky is this transaction?"**

But more importantly:

> **"Why is it risky, and what should I do about it?"**

ChargeGuard AI addresses this by transforming a machine-learning prediction into an interpretable business decision.

---

# 🎯 Problem Statement

This project was developed for the **AI Risk Manager** track.

### Track

**AI Risk Manager**

### Track objective

Build a working detector, verifier, or auto-responder for a class of business loss with measured model performance.

### ChargeGuard's focus

ChargeGuard focuses on:

> **Transaction-level chargeback risk assessment.**

The goal is to identify transactions that exhibit behavioral characteristics associated with increased chargeback risk and recommend an appropriate business action.

---

# 💡 Core Idea

ChargeGuard takes transaction attributes such as:

- Transaction amount
- Account age
- Previous orders
- Previous refunds
- Previous chargebacks
- Recent transaction velocity
- Device changes
- Billing/shipping mismatch

and sends them through a trained machine-learning model.

The model returns a probability representing the estimated chargeback risk.

That probability is then converted into a business-friendly risk level.

### Risk mapping

| Risk Score | Risk Level | Recommended Action |
|---|---|---|
| `< 30%` | 🟢 LOW | APPROVE |
| `30–69.99%` | 🟡 MEDIUM | VERIFY |
| `≥ 70%` | 🔴 HIGH | HOLD |

This allows the ML prediction to become an operational decision rather than just a number.

---

# 🧠 System Architecture

```text
                    ┌─────────────────────────┐
                    │      Merchant/User      │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │    ChargeGuard Web UI   │
                    │     HTML + CSS + JS     │
                    └────────────┬────────────┘
                                 │
                         Transaction JSON
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │       Flask API         │
                    │       /predict          │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │     Input Validation    │
                    │   + Feature Formatting  │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │    Random Forest ML     │
                    │         Model           │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │    Risk Probability     │
                    │        0–100%            │
                    └────────────┬────────────┘
                                 │
                    ┌────────────┴────────────┐
                    ▼                         ▼
          ┌──────────────────┐      ┌──────────────────┐
          │ Risk Classification│      │ Explainability  │
          │ LOW/MEDIUM/HIGH   │      │ Risk Signals    │
          └─────────┬────────┘      └─────────┬────────┘
                    │                         │
                    └────────────┬────────────┘
                                 ▼
                    ┌─────────────────────────┐
                    │     Business Decision   │
                    │ APPROVE / VERIFY / HOLD │
                    └─────────────────────────┘
