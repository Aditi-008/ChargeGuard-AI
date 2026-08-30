import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load our dataset
data = pd.read_csv("transactions.csv")


# Features that the AI will use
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


# X = input information
X = data[features]


# y = answer we want the AI to predict
y = data["chargeback"]


# First split:
# 70% training
# 30% temporary data
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)


# Second split:
# Half of temporary data → validation
# Half → final test
X_validation, X_test, y_validation, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)


print("Dataset split completed!")
print()

print("Training samples:", len(X_train))
print("Validation samples:", len(X_validation))
print("Test samples:", len(X_test))

print()

print("Total samples:", len(X_train) + len(X_validation) + len(X_test))
# Create the Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)


# Train the model using training data
model.fit(X_train, y_train)


print()
print("Model trained successfully!")
# Make predictions on the held-out test data
risk_probability = model.predict_proba(X_test)[:, 1]

y_pred = (risk_probability >= 0.50).astype(int)

print()
print("Risk scores generated!")

print()
print("First 10 transactions:")

for i in range(10):
    print(
        "Transaction",
        i + 1,
        "→ Risk:",
        round(risk_probability[i] * 100, 2),
        "%"
    )


# Calculate evaluation metrics
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)


print()
print("===== MODEL PERFORMANCE =====")

print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))


print()
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print()
print("===== FEATURE IMPORTANCE =====")

importance = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    by="importance",
    ascending=False
)

print(importance)
# Convert risk probability into a risk level
def get_risk_level(score):
    if score < 0.30:
        return "LOW"
    elif score < 0.70:
        return "MEDIUM"
    else:
        return "HIGH"


# Convert risk level into a business action
def get_action(risk_level):
    if risk_level == "LOW":
        return "APPROVE"
    elif risk_level == "MEDIUM":
        return "VERIFY"
    else:
        return "HOLD"


print()
print("===== CHARGEGUARD DECISION =====")

for i in range(10):
    score = risk_probability[i]
    level = get_risk_level(score)
    action = get_action(level)

    print(
        "Transaction",
        i + 1,
        "→ Risk:",
        round(score * 100, 2),
        "% |",
        level,
        "|",
        action
    )
    # Prototype business costs
FP_COST = 100
FN_COST = 2000


# Extract confusion matrix values
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()


# Calculate financial impact
false_positive_cost = fp * FP_COST
false_negative_cost = fn * FN_COST

total_cost = false_positive_cost + false_negative_cost


print()
print("===== FINANCIAL IMPACT =====")

print("False positives:", fp)
print("False negatives:", fn)

print("False positive cost: ₹", false_positive_cost)
print("False negative cost: ₹", false_negative_cost)

print("Total expected cost: ₹", total_cost)

# ============================================================
# THRESHOLD OPTIMIZATION
# ============================================================

print()
print("===== THRESHOLD OPTIMIZATION =====")

threshold_results = []

thresholds = [
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90
]

# Get probabilities for the VALIDATION set
validation_probability = model.predict_proba(X_validation)[:, 1]

for threshold in thresholds:

    validation_prediction = (
        validation_probability >= threshold
    ).astype(int)

    tn_v, fp_v, fn_v, tp_v = confusion_matrix(
        y_validation,
        validation_prediction
    ).ravel()

    fp_cost = fp_v * FP_COST
    fn_cost = fn_v * FN_COST

    total_cost = fp_cost + fn_cost

    precision_v = precision_score(
        y_validation,
        validation_prediction,
        zero_division=0
    )

    recall_v = recall_score(
        y_validation,
        validation_prediction,
        zero_division=0
    )

    threshold_results.append({
        "threshold": threshold,
        "precision": precision_v,
        "recall": recall_v,
        "false_positives": fp_v,
        "false_negatives": fn_v,
        "total_cost": total_cost
    })


results = pd.DataFrame(threshold_results)

print(results.to_string(index=False))


# Select threshold with minimum expected cost
best_threshold = results.loc[
    results["total_cost"].idxmin(),
    "threshold"
]

best_validation_cost = results["total_cost"].min()


print()
print("===== OPTIMAL THRESHOLD =====")
print("Best threshold:", best_threshold)
print("Validation expected cost: ₹", best_validation_cost)
# ============================================================
# FINAL HELD-OUT TEST EVALUATION
# ============================================================

final_threshold = best_threshold

final_prediction = (
    risk_probability >= final_threshold
).astype(int)

final_precision = precision_score(
    y_test,
    final_prediction,
    zero_division=0
)

final_recall = recall_score(
    y_test,
    final_prediction,
    zero_division=0
)

final_f1 = f1_score(
    y_test,
    final_prediction,
    zero_division=0
)

tn_final, fp_final, fn_final, tp_final = confusion_matrix(
    y_test,
    final_prediction
).ravel()

final_fp_cost = fp_final * FP_COST
final_fn_cost = fn_final * FN_COST
final_total_cost = final_fp_cost + final_fn_cost


# ============================================================
# FINAL HELD-OUT TEST EVALUATION
# ============================================================

final_threshold = best_threshold

final_prediction = (
    risk_probability >= final_threshold
).astype(int)

final_precision = precision_score(
    y_test,
    final_prediction,
    zero_division=0
)

final_recall = recall_score(
    y_test,
    final_prediction,
    zero_division=0
)

final_f1 = f1_score(
    y_test,
    final_prediction,
    zero_division=0
)

tn_final, fp_final, fn_final, tp_final = confusion_matrix(
    y_test,
    final_prediction
).ravel()

final_fp_cost = fp_final * FP_COST
final_fn_cost = fn_final * FN_COST
final_total_cost = final_fp_cost + final_fn_cost


print()
print("========================================")
print("FINAL HELD-OUT TEST RESULTS")
print("========================================")

print("Selected threshold:", final_threshold)

print("Precision:", round(final_precision, 4))
print("Recall:", round(final_recall, 4))
print("F1 Score:", round(final_f1, 4))

print()
print("Confusion Matrix:")
print(
    [[tn_final, fp_final],
     [fn_final, tp_final]]
)

print()
print("False positives:", fp_final)
print("False negatives:", fn_final)

print("False positive cost: ₹", final_fp_cost)
print("False negative cost: ₹", final_fn_cost)

print("Total expected cost: ₹", final_total_cost)

# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(model, "chargeguard_model.pkl")

print()
print("========================================")
print("MODEL SAVED SUCCESSFULLY")
print("========================================")
print("File: chargeguard_model.pkl")