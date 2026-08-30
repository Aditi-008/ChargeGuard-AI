from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import time

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.ensemble import RandomForestClassifier


app = Flask(__name__)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

model = joblib.load("chargeguard_model.pkl")


# ============================================================
# FEATURES USED BY THE MODEL
# ============================================================

features = [
    "amount",
    "account_age_days",
    "previous_orders",
    "previous_refunds",
    "previous_chargebacks",
    "transactions_last_1h",
    "transactions_last_24h",
    "device_change",
    "billing_shipping_mismatch"
]


# ============================================================
# ⚠️ CONFIG — VERIFY THESE MATCH YOUR DATASET
# ============================================================
#
# TARGET_COLUMN must be the exact column name in transactions.csv
# that holds the 0/1 chargeback label. Common names are listed
# below and auto-detected — if none match, edit this list.
#
# FP_COST / FN_COST match the numbers already shown on your
# Financial Impact section (₹100 / ₹2,000).
#
# TEST_SIZE / RANDOM_STATE control the held-out split used to
# recompute validation metrics below. These are independent of
# whatever split you used during original training, so exact
# numbers (31.45% precision etc.) may differ slightly — that is
# expected and fine; what matters is that the methodology is
# transparent and reproducible.
# ============================================================

CANDIDATE_TARGET_COLUMNS = [
    "is_chargeback",
    "chargeback",
    "label",
    "target",
    "is_fraud",
    "fraud"
]

FP_COST = 100
FN_COST = 2000

TEST_SIZE = 0.2
RANDOM_STATE = 42

STABILITY_RUNS = 5

# ------------------------------------------------------------
# OPERATIONAL CONSTRAINT
# ------------------------------------------------------------
# Pure cost-minimization can select a threshold that flags
# nearly every transaction (since FN cost >> FP cost). That is
# cost-optimal on paper but operationally unusable — no business
# can put 90%+ of transactions through manual review.
#
# MAX_FLAG_RATE caps how many transactions may be flagged
# (VERIFY/HOLD) at the selected threshold. Among thresholds that
# satisfy this cap, we pick the one with lowest expected cost.
# The unconstrained optimum is still reported separately so the
# trade-off is visible and explainable.
# ------------------------------------------------------------

MAX_FLAG_RATE = 0.25


# ============================================================
# LOAD TRAINING DATA
# ============================================================
# Used to find the "normal" / typical value of each feature.
# This allows us to calculate transaction-specific impact.
# ============================================================

try:

    reference_data = pd.read_csv("transactions.csv")

    reference_values = (
        reference_data[features]
        .median()
    )

except Exception:

    reference_data = None
    reference_values = None


# ============================================================
# RISK LEVEL
# ============================================================

def get_risk_level(score):

    if score < 0.30:
        return "LOW"

    elif score < 0.70:
        return "MEDIUM"

    return "HIGH"


# ============================================================
# BUSINESS ACTION
# ============================================================

def get_action(risk_level):

    if risk_level == "LOW":
        return "APPROVE"

    elif risk_level == "MEDIUM":
        return "VERIFY"

    return "HOLD"


# ============================================================
# RISK REASONS
# ============================================================

def get_reasons(transaction):

    reasons = []


    # --------------------------------------------------------
    # AMOUNT
    # --------------------------------------------------------

    if transaction["amount"] > 1000:

        reasons.append({
            "title": "High transaction amount",
            "description":
                "The transaction value is significantly elevated and increases chargeback exposure.",
            "severity": "HIGH"
        })

    elif transaction["amount"] > 700:

        reasons.append({
            "title": "Elevated transaction amount",
            "description":
                "The transaction value is above the normal range and contributes to higher risk.",
            "severity": "MEDIUM"
        })


    # --------------------------------------------------------
    # ACCOUNT AGE
    # --------------------------------------------------------

    if transaction["account_age_days"] < 30:

        reasons.append({
            "title": "Very new account",
            "description":
                "The account has very limited history, increasing uncertainty around the transaction.",
            "severity": "HIGH"
        })

    elif transaction["account_age_days"] < 90:

        reasons.append({
            "title": "New account detected",
            "description":
                "Recently created accounts generally carry a higher uncertainty profile.",
            "severity": "MEDIUM"
        })


    # --------------------------------------------------------
    # PREVIOUS CHARGEBACKS
    # --------------------------------------------------------

    if transaction["previous_chargebacks"] > 0:

        reasons.append({
            "title": "Previous chargebacks detected",
            "description":
                "Historical chargebacks are a strong indicator of future dispute risk.",
            "severity": "HIGH"
        })


    # --------------------------------------------------------
    # REFUNDS
    # --------------------------------------------------------

    if transaction["previous_refunds"] >= 2:

        reasons.append({
            "title": "Multiple previous refunds",
            "description":
                "Repeated refunds increase the transaction's historical risk profile.",
            "severity": "MEDIUM"
        })


    # --------------------------------------------------------
    # 1 HOUR VELOCITY
    # --------------------------------------------------------

    if transaction["transactions_last_1h"] >= 5:

        reasons.append({
            "title": "Unusual transaction velocity",
            "description":
                "Multiple transactions within a short period may indicate abnormal activity.",
            "severity": "HIGH"
        })


    # --------------------------------------------------------
    # 24 HOUR VELOCITY
    # --------------------------------------------------------

    if transaction["transactions_last_24h"] >= 15:

        reasons.append({
            "title": "High daily transaction volume",
            "description":
                "Transaction frequency over the last 24 hours is elevated.",
            "severity": "MEDIUM"
        })


    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------

    if transaction["device_change"] == 1:

        reasons.append({
            "title": "Device change detected",
            "description":
                "The transaction originated from a device different from previous activity.",
            "severity": "MEDIUM"
        })


    # --------------------------------------------------------
    # BILLING / SHIPPING
    # --------------------------------------------------------

    if transaction["billing_shipping_mismatch"] == 1:

        reasons.append({
            "title": "Billing/shipping mismatch",
            "description":
                "Billing and shipping information do not match.",
            "severity": "HIGH"
        })


    # --------------------------------------------------------
    # PREVIOUS ORDERS
    # --------------------------------------------------------

    if transaction["previous_orders"] == 0:

        reasons.append({
            "title": "No previous order history",
            "description":
                "The customer has no established purchase history.",
            "severity": "MEDIUM"
        })


    # --------------------------------------------------------
    # FALLBACK
    # --------------------------------------------------------

    if not reasons:

        reasons.append({
            "title": "No major risk signals",
            "description":
                "The transaction does not currently show significant risk indicators.",
            "severity": "LOW"
        })


    return reasons[:5]


# ============================================================
# TRANSACTION-SPECIFIC FEATURE IMPACT
# ============================================================
#
# IMPORTANT:
#
# Random Forest feature_importances_ is GLOBAL.
#
# This function calculates which features mattered most
# for THIS PARTICULAR transaction.
#
# We temporarily replace one feature with its typical
# dataset value and observe how much the prediction changes.
#
# Larger prediction change = larger transaction-specific impact.
#
# NOTE: because this is a "swap with typical value" method,
# a feature whose value already equals the typical value can
# show 0% impact even if it matters a lot globally. The UI
# labels this panel accordingly so it isn't misread.
# ============================================================

def get_transaction_feature_impact(
    transaction,
    original_probability
):

    if reference_values is None:

        return {
            feature: round(float(importance) * 100, 2)
            for feature, importance in zip(
                features,
                model.feature_importances_
            )
        }


    impacts = {}


    for feature in features:

        try:

            modified_transaction = transaction.copy()

            modified_transaction[feature] = (
                reference_values[feature]
            )

            modified_data = pd.DataFrame(
                [modified_transaction]
            )[features]

            modified_probability = float(
                model.predict_proba(
                    modified_data
                )[0][1]
            )

            impact = abs(
                original_probability -
                modified_probability
            )

            impacts[feature] = impact


        except Exception:

            impacts[feature] = 0.0


    total_impact = sum(impacts.values())


    if total_impact > 0:

        normalized = {

            feature: round(
                (value / total_impact) * 100,
                2
            )

            for feature, value
            in impacts.items()
        }

        difference = round(
            100 - sum(normalized.values()),
            2
        )

        if difference != 0:

            highest_feature = max(
                normalized,
                key=normalized.get
            )

            normalized[highest_feature] = round(
                normalized[highest_feature] + difference,
                2
            )

        return normalized


    return {
        feature: round(float(importance) * 100, 2)
        for feature, importance in zip(
            features,
            model.feature_importances_
        )
    }


# ============================================================
# LOCAL FEATURE SIGNALS
# ============================================================

def get_feature_signals(transaction):

    signals = []


    # ========================================================
    # AMOUNT
    # ========================================================

    if transaction["amount"] > 1000:

        signals.append({
            "feature": "Transaction Amount",
            "impact": "HIGH",
            "value": transaction["amount"],
            "reason": "High transaction value"
        })

    elif transaction["amount"] > 700:

        signals.append({
            "feature": "Transaction Amount",
            "impact": "MEDIUM",
            "value": transaction["amount"],
            "reason": "Elevated transaction value"
        })

    else:

        signals.append({
            "feature": "Transaction Amount",
            "impact": "LOW",
            "value": transaction["amount"],
            "reason": "Transaction value is within normal range"
        })


    # ========================================================
    # ACCOUNT AGE
    # ========================================================

    if transaction["account_age_days"] < 30:

        impact = "HIGH"
        reason = "Very new account"

    elif transaction["account_age_days"] < 90:

        impact = "MEDIUM"
        reason = "Relatively new account"

    else:

        impact = "LOW"
        reason = "Established account"


    signals.append({
        "feature": "Account Age",
        "impact": impact,
        "value": transaction["account_age_days"],
        "reason": reason
    })


    # ========================================================
    # PREVIOUS ORDERS
    # ========================================================

    if transaction["previous_orders"] == 0:

        impact = "MEDIUM"
        reason = "No previous purchase history"

    elif transaction["previous_orders"] < 3:

        impact = "LOW"
        reason = "Limited purchase history"

    else:

        impact = "LOW"
        reason = "Established purchase history"


    signals.append({
        "feature": "Previous Orders",
        "impact": impact,
        "value": transaction["previous_orders"],
        "reason": reason
    })


    # ========================================================
    # PREVIOUS CHARGEBACKS
    # ========================================================

    if transaction["previous_chargebacks"] > 0:

        signals.append({
            "feature": "Previous Chargebacks",
            "impact": "HIGH",
            "value": transaction["previous_chargebacks"],
            "reason": "Historical chargebacks detected"
        })

    else:

        signals.append({
            "feature": "Previous Chargebacks",
            "impact": "LOW",
            "value": 0,
            "reason": "No historical chargebacks"
        })


    # ========================================================
    # REFUNDS
    # ========================================================

    if transaction["previous_refunds"] >= 2:

        impact = "MEDIUM"
        reason = "Multiple refunds detected"

    else:

        impact = "LOW"
        reason = "Refund history is limited"


    signals.append({
        "feature": "Previous Refunds",
        "impact": impact,
        "value": transaction["previous_refunds"],
        "reason": reason
    })


    # ========================================================
    # 1H TRANSACTION VELOCITY
    # ========================================================

    if transaction["transactions_last_1h"] >= 5:

        signals.append({
            "feature": "1H Transaction Velocity",
            "impact": "HIGH",
            "value": transaction["transactions_last_1h"],
            "reason": "Unusually high short-term activity"
        })

    else:

        signals.append({
            "feature": "1H Transaction Velocity",
            "impact": "LOW",
            "value": transaction["transactions_last_1h"],
            "reason": "Short-term activity appears normal"
        })


    # ========================================================
    # 24H TRANSACTION VELOCITY
    # ========================================================

    if transaction["transactions_last_24h"] >= 15:

        impact = "HIGH"
        reason = "High daily transaction volume"

    elif transaction["transactions_last_24h"] >= 8:

        impact = "MEDIUM"
        reason = "Elevated daily transaction volume"

    else:

        impact = "LOW"
        reason = "Daily transaction activity appears normal"


    signals.append({
        "feature": "24H Transaction Velocity",
        "impact": impact,
        "value": transaction["transactions_last_24h"],
        "reason": reason
    })


    # ========================================================
    # DEVICE CHANGE
    # ========================================================

    if transaction["device_change"] == 1:

        signals.append({
            "feature": "Device Change",
            "impact": "MEDIUM",
            "value": 1,
            "reason": "New device detected"
        })

    else:

        signals.append({
            "feature": "Device Change",
            "impact": "LOW",
            "value": 0,
            "reason": "Known device"
        })


    # ========================================================
    # BILLING / SHIPPING
    # ========================================================

    if transaction["billing_shipping_mismatch"] == 1:

        signals.append({
            "feature": "Billing / Shipping",
            "impact": "HIGH",
            "value": 1,
            "reason": "Information mismatch detected"
        })

    else:

        signals.append({
            "feature": "Billing / Shipping",
            "impact": "LOW",
            "value": 0,
            "reason": "Information matches"
        })


    return signals


# ============================================================
# MODEL PREDICTION
# ============================================================

def predict_transaction(transaction):

    input_data = pd.DataFrame(
        [transaction]
    )[features]

    probability = float(
        model.predict_proba(
            input_data
        )[0][1]
    )

    risk_level = get_risk_level(probability)
    action = get_action(risk_level)
    reasons = get_reasons(transaction)
    signals = get_feature_signals(transaction)

    transaction_feature_impact = (
        get_transaction_feature_impact(
            transaction,
            probability
        )
    )

    return {

        "risk": round(probability * 100, 2),

        "risk_level": risk_level,

        "action": action,

        "reasons": reasons,

        "signals": signals,

        "feature_importance": transaction_feature_impact
    }


# ============================================================
# ⭐ VALIDATION METRICS
# ============================================================
#
# Everything below powers the "Validation & Trust" section of
# the website: confusion matrix, cost-vs-threshold curve,
# baseline comparison, a simple fairness check, a stability
# check across random seeds, and a short model card.
#
# All of it is computed ONCE (cached in _metrics_cache) the
# first time /metrics is called, so the demo stays fast.
# ============================================================

_metrics_cache = None


def _detect_target_column(df):

    for col in CANDIDATE_TARGET_COLUMNS:

        if col in df.columns:

            return col

    return None


def _confusion_dict(y_true, y_pred):

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    }


def _expected_cost(fp, fn):

    return int(fp * FP_COST + fn * FN_COST)


def compute_model_metrics(force=False):

    global _metrics_cache

    if _metrics_cache is not None and not force:

        return _metrics_cache


    if reference_data is None:

        return None


    target_col = _detect_target_column(reference_data)

    if target_col is None:

        return None


    try:

        X = reference_data[features]
        y = reference_data[target_col].astype(int)


        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y
        )

        X_train = X_train.reset_index(drop=True)
        X_test = X_test.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)
        y_test = y_test.reset_index(drop=True)


        probs = model.predict_proba(X_test)[:, 1]


        # ----------------------------------------------------
        # COST-VS-THRESHOLD CURVE
        # ----------------------------------------------------

        thresholds = np.round(
            np.arange(0.01, 1.00, 0.01), 2
        )

        n_total = len(y_test)

        cost_curve = []

        best_threshold_unconstrained = 0.5
        best_cost_unconstrained = None

        best_threshold_constrained = None
        best_cost_constrained = None

        for t in thresholds:

            preds = (probs >= t).astype(int)

            conf = _confusion_dict(y_test, preds)

            cost = _expected_cost(
                conf["false_positive"],
                conf["false_negative"]
            )

            flag_rate = round(
                (conf["true_positive"] + conf["false_positive"])
                / n_total,
                4
            )

            cost_curve.append({
                "threshold": float(t),
                "cost": cost,
                "flag_rate": flag_rate
            })

            # Unconstrained optimum (pure cost minimization)

            if (
                best_cost_unconstrained is None or
                cost < best_cost_unconstrained
            ):

                best_cost_unconstrained = cost
                best_threshold_unconstrained = float(t)

            # Constrained optimum (cost minimized, but flag
            # rate capped so the model stays operationally usable)

            if flag_rate <= MAX_FLAG_RATE:

                if (
                    best_cost_constrained is None or
                    cost < best_cost_constrained
                ):

                    best_cost_constrained = cost
                    best_threshold_constrained = float(t)


        # Fall back to the unconstrained optimum only if no
        # threshold satisfies the flag-rate cap at all.

        if best_threshold_constrained is None:

            best_threshold = best_threshold_unconstrained
            best_cost = best_cost_unconstrained
            constraint_satisfied = False

        else:

            best_threshold = best_threshold_constrained
            best_cost = best_cost_constrained
            constraint_satisfied = True


        # ----------------------------------------------------
        # FINAL METRICS AT OPTIMAL THRESHOLD
        # ----------------------------------------------------

        final_preds = (
            probs >= best_threshold
        ).astype(int)

        conf_matrix = _confusion_dict(
            y_test, final_preds
        )

        flag_rate_at_optimal = round(
            (
                conf_matrix["true_positive"] +
                conf_matrix["false_positive"]
            ) / n_total,
            4
        )

        precision = round(
            float(
                precision_score(
                    y_test, final_preds, zero_division=0
                )
            ) * 100, 2
        )

        recall = round(
            float(
                recall_score(
                    y_test, final_preds, zero_division=0
                )
            ) * 100, 2
        )

        f1 = round(
            float(
                f1_score(
                    y_test, final_preds, zero_division=0
                )
            ) * 100, 2
        )

        ml_cost = _expected_cost(
            conf_matrix["false_positive"],
            conf_matrix["false_negative"]
        )


        # ----------------------------------------------------
        # BASELINE (NAIVE RULE) COMPARISON
        # ----------------------------------------------------

        baseline_preds = (
            (X_test["amount"] > 1000) |
            (X_test["account_age_days"] < 30)
        ).astype(int)

        baseline_conf = _confusion_dict(
            y_test, baseline_preds
        )

        baseline_cost = _expected_cost(
            baseline_conf["false_positive"],
            baseline_conf["false_negative"]
        )

        cost_reduction_pct = (
            round(
                (
                    (baseline_cost - ml_cost) /
                    baseline_cost
                ) * 100,
                1
            )
            if baseline_cost > 0
            else 0.0
        )


        # ----------------------------------------------------
        # FAIRNESS CHECK — new vs established accounts
        # ----------------------------------------------------

        new_mask = (X_test["account_age_days"] < 90).values
        old_mask = ~new_mask

        def segment_fp_rate(mask):

            seg_true = y_test.values[mask]
            seg_pred = final_preds[mask]

            negatives = (seg_true == 0)

            if negatives.sum() == 0:

                return None

            fp = int(
                ((seg_pred == 1) & (seg_true == 0)).sum()
            )

            return round(
                (fp / negatives.sum()) * 100, 2
            )

        fairness = {
            "new_account_fp_rate":
                segment_fp_rate(new_mask),

            "established_account_fp_rate":
                segment_fp_rate(old_mask),

            "new_account_count":
                int(new_mask.sum()),

            "established_account_count":
                int(old_mask.sum())
        }


        # ----------------------------------------------------
        # STABILITY CHECK — retrain across random seeds
        # ----------------------------------------------------

        stability = []

        try:

            base_params = model.get_params()

            for seed in range(STABILITY_RUNS):

                seed_params = dict(base_params)
                seed_params["random_state"] = seed

                seed_model = RandomForestClassifier(
                    **seed_params
                )

                seed_model.fit(X_train, y_train)

                seed_probs = seed_model.predict_proba(
                    X_test
                )[:, 1]

                seed_preds = (
                    seed_probs >= best_threshold
                ).astype(int)

                stability.append({
                    "seed": seed,
                    "precision": round(
                        float(
                            precision_score(
                                y_test, seed_preds,
                                zero_division=0
                            )
                        ) * 100, 2
                    ),
                    "recall": round(
                        float(
                            recall_score(
                                y_test, seed_preds,
                                zero_division=0
                            )
                        ) * 100, 2
                    )
                })

        except Exception:

            stability = []


        # ----------------------------------------------------
        # MODEL CARD
        # ----------------------------------------------------

        model_card = {

            "algorithm": type(model).__name__,

            "n_estimators": getattr(
                model, "n_estimators", None
            ),

            "max_depth": getattr(
                model, "max_depth", None
            ),

            "features_used": features,

            "training_rows": int(len(X_train)),

            "test_rows": int(len(X_test)),

            "target_column": target_col,

            "optimal_threshold": best_threshold,

            "selection_method": (
                f"Cost-minimizing threshold, constrained to a "
                f"maximum {int(MAX_FLAG_RATE * 100)}% flag rate"
                if constraint_satisfied else
                "Pure cost-minimizing threshold (no threshold "
                "satisfied the flag-rate constraint)"
            ),

            "known_limitations": [
                "Precision is intentionally low because the "
                "model is threshold-tuned to minimize expensive "
                "missed chargebacks (false negatives), not to "
                "minimize false positives.",

                "Pure cost-minimization would flag nearly every "
                "transaction because a missed chargeback costs "
                f"20x more than an unnecessary review. We cap "
                f"the flag rate at {int(MAX_FLAG_RATE * 100)}% "
                "so the model stays operationally usable, "
                "trading a small amount of cost efficiency for "
                "practicality.",

                "Per-transaction feature impact reflects "
                "sensitivity vs. a typical transaction, not a "
                "causal attribution.",

                "Fairness has only been checked across one "
                "segment (account age); it has not been "
                "evaluated across other demographic dimensions."
            ]
        }


        result = {

            "confusion_matrix": conf_matrix,

            "precision": precision,

            "recall": recall,

            "f1": f1,

            "optimal_threshold": best_threshold,

            "flag_rate_at_optimal": flag_rate_at_optimal,

            "max_flag_rate": MAX_FLAG_RATE,

            "constraint_satisfied": constraint_satisfied,

            "unconstrained_threshold":
                best_threshold_unconstrained,

            "unconstrained_cost":
                best_cost_unconstrained,

            "cost_curve": cost_curve,

            "ml_cost": ml_cost,

            "baseline_cost": baseline_cost,

            "baseline_confusion_matrix": baseline_conf,

            "cost_reduction_pct": cost_reduction_pct,

            "fairness": fairness,

            "stability": stability,

            "model_card": model_card,

            "test_size": int(len(X_test))
        }

        _metrics_cache = result

        return result


    except Exception as e:

        return {
            "error": str(e)
        }


# ============================================================
# HOME
# ============================================================

@app.route(
    "/",
    methods=["GET"]
)
def home():

    return render_template(
        "index.html"
    )


# ============================================================
# PREDICTION API
# ============================================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    start_time = time.time()

    try:

        data = request.get_json()


        if not data:

            return jsonify({
                "success": False,
                "error": "No transaction data received."
            }), 400


        transaction = {

            "amount": float(data["amount"]),

            "account_age_days":
                int(data["account_age_days"]),

            "previous_orders":
                int(data["previous_orders"]),

            "previous_refunds":
                int(data["previous_refunds"]),

            "previous_chargebacks":
                int(data["previous_chargebacks"]),

            "transactions_last_1h":
                int(data["transactions_last_1h"]),

            "transactions_last_24h":
                int(data["transactions_last_24h"]),

            "device_change":
                int(data["device_change"]),

            "billing_shipping_mismatch":
                int(data["billing_shipping_mismatch"])
        }


        result = predict_transaction(transaction)

        latency_ms = round(
            (time.time() - start_time) * 1000, 2
        )

        return jsonify({

            "success": True,

            "latency_ms": latency_ms,

            **result

        })


    except KeyError as e:

        return jsonify({
            "success": False,
            "error": f"Missing field: {str(e)}"
        }), 400


    except ValueError as e:

        return jsonify({
            "success": False,
            "error": f"Invalid transaction value: {str(e)}"
        }), 400


    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 400


# ============================================================
# WHAT-IF SIMULATOR API
# ============================================================

@app.route(
    "/simulate",
    methods=["POST"]
)
def simulate():

    try:

        data = request.get_json()

        if not data:

            return jsonify({
                "success": False,
                "error": "No simulation data received."
            }), 400

        transaction = {

            "amount": float(data["amount"]),

            "account_age_days":
                int(data["account_age_days"]),

            "previous_orders":
                int(data["previous_orders"]),

            "previous_refunds":
                int(data["previous_refunds"]),

            "previous_chargebacks":
                int(data["previous_chargebacks"]),

            "transactions_last_1h":
                int(data["transactions_last_1h"]),

            "transactions_last_24h":
                int(data["transactions_last_24h"]),

            "device_change":
                int(data["device_change"]),

            "billing_shipping_mismatch":
                int(data["billing_shipping_mismatch"])
        }

        result = predict_transaction(transaction)

        return jsonify({
            "success": True,
            "risk": result["risk"],
            "risk_level": result["risk_level"],
            "action": result["action"]
        })


    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 400


# ============================================================
# ⭐ VALIDATION METRICS API
# ============================================================
#
# Powers the Validation & Trust section. Computed once and
# cached — call with ?refresh=1 to force recomputation.
# ============================================================

@app.route(
    "/metrics",
    methods=["GET"]
)
def metrics():

    force = request.args.get("refresh") == "1"

    result = compute_model_metrics(force=force)

    if result is None:

        return jsonify({
            "success": False,
            "error":
                "Metrics unavailable — transactions.csv "
                "not found, or no matching target column "
                "in CANDIDATE_TARGET_COLUMNS. Edit that list "
                "in app.py to match your dataset."
        }), 404


    if "error" in result:

        return jsonify({
            "success": False,
            "error": result["error"]
        }), 500


    return jsonify({
        "success": True,
        **result
    })


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":

    app.run(

        debug=True,

        host="127.0.0.1",

        port=5000
    )