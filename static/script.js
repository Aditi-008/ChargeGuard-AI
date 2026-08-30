const form = document.getElementById("transactionForm");

const riskScore = document.getElementById("riskScore");
const riskLevel = document.getElementById("riskLevel");
const riskAction = document.getElementById("riskAction");
const decisionText = document.getElementById("decisionText");
const riskRing = document.getElementById("riskRing");

const reasonsContainer =
    document.getElementById("reasonsContainer");

const featureContainer =
    document.getElementById("featureContainer");

const scanButton =
    document.getElementById("scanButton");


// ============================================================
// GET TRANSACTION DATA
// ============================================================

function getTransactionData() {

    return {

        amount:
            Number(document.getElementById("amount").value),

        account_age_days:
            Number(document.getElementById("account_age_days").value),

        previous_orders:
            Number(document.getElementById("previous_orders").value),

        previous_refunds:
            Number(document.getElementById("previous_refunds").value),

        previous_chargebacks:
            Number(document.getElementById("previous_chargebacks").value),

        transactions_last_1h:
            Number(document.getElementById("transactions_last_1h").value),

        transactions_last_24h:
            Number(document.getElementById("transactions_last_24h").value),

        device_change:
            document.getElementById("device_change").checked
                ? 1
                : 0,

        billing_shipping_mismatch:
            document.getElementById(
                "billing_shipping_mismatch"
            ).checked
                ? 1
                : 0
    };
}


// ============================================================
// MAIN ANALYZER
// ============================================================

form.addEventListener("submit", async function(event) {

    event.preventDefault();

    scanButton.innerHTML =
        "⟳ ANALYZING TRANSACTION...";

    scanButton.disabled = true;

    const transaction =
        getTransactionData();

    try {

        const response =
            await fetch("/predict", {

                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body:
                    JSON.stringify(transaction)
            });


        const result =
            await response.json();


        if (!result.success) {

            alert(result.error);

            return;
        }


        updateRisk(result);

        updateReasons(result.reasons);

        updateSignals(result.signals);

        updateFeatures(
            result.feature_importance
        );

        updateDecisionMessage(result);

        // Scroll smoothly to intelligence section
        const intelligence =
            document.getElementById(
                "intelligence"
            );

        if (intelligence) {

            setTimeout(() => {

                intelligence.scrollIntoView({
                    behavior: "smooth"
                });

            }, 300);
        }

    }

    catch(error) {

        alert(
            "Unable to connect to ChargeGuard AI."
        );

        console.error(error);

    }

    finally {

        scanButton.innerHTML =
            "⚡ ANALYZE TRANSACTION <span class='button-arrow'>→</span>";

        scanButton.disabled = false;
    }

});


// ============================================================
// UPDATE RISK
// ============================================================

function updateRisk(result) {

    const score =
        result.risk;


    riskScore.textContent =
        score.toFixed(1) + "%";


    riskLevel.textContent =
        result.risk_level;


    riskAction.textContent =
        result.action === "HOLD"
            ? "Transaction should be held"
            : result.action === "VERIFY"
                ? "Additional verification recommended"
                : "Transaction appears safe";


    decisionText.textContent =
        result.action;


    const circumference = 553;


    const offset =
        circumference -
        (score / 100) * circumference;


    riskRing.style.strokeDashoffset =
        offset;


    if (result.risk_level === "HIGH") {

        riskRing.style.stroke =
            "#ff4d6d";

        riskLevel.style.color =
            "#ff4d6d";

        decisionText.style.color =
            "#ff4d6d";

    }

    else if (result.risk_level === "MEDIUM") {

        riskRing.style.stroke =
            "#f59e0b";

        riskLevel.style.color =
            "#f59e0b";

        decisionText.style.color =
            "#f59e0b";

    }

    else {

        riskRing.style.stroke =
            "#22c55e";

        riskLevel.style.color =
            "#22c55e";

        decisionText.style.color =
            "#22c55e";
    }
}


// ============================================================
// AI DECISION MESSAGE
// ============================================================

function updateDecisionMessage(result) {

    const element =
        document.getElementById(
            "aiDecisionMessage"
        );

    if (!element) return;


    if (result.action === "HOLD") {

        element.innerHTML = `
            <strong>ChargeGuard recommends HOLD.</strong>
            <span>
                Multiple risk indicators suggest that this
                transaction requires manual verification.
            </span>
        `;

    }

    else if (result.action === "VERIFY") {

        element.innerHTML = `
            <strong>ChargeGuard recommends VERIFY.</strong>
            <span>
                The transaction shows moderate risk.
                Additional verification can reduce exposure.
            </span>
        `;

    }

    else {

        element.innerHTML = `
            <strong>ChargeGuard recommends APPROVE.</strong>
            <span>
                The transaction currently shows a low
                estimated chargeback risk.
            </span>
        `;
    }
}


// ============================================================
// RISK REASONS
// ============================================================

function updateReasons(reasons) {

    if (!reasonsContainer)
        return;


    reasonsContainer.innerHTML = "";


    reasons.forEach(reason => {

        const element =
            document.createElement("div");


        element.className =
            "reason";


        element.innerHTML = `

            <div class="reason-icon">
                ${reason.severity === "HIGH"
                    ? "!"
                    : reason.severity === "MEDIUM"
                        ? "•"
                        : "✓"}
            </div>

            <div>

                <strong>
                    ${reason.title}
                </strong>

                <p>
                    ${reason.description}
                </p>

            </div>

        `;


        reasonsContainer.appendChild(
            element
        );
    });
}


// ============================================================
// LOCAL AI SIGNALS
// ============================================================

function updateSignals(signals) {

    const container =
        document.getElementById(
            "signalContainer"
        );

    if (!container)
        return;


    container.innerHTML = "";


    signals.forEach(signal => {

        const row =
            document.createElement("div");


        row.className =
            "signal-row";


        const impactClass =
            signal.impact.toLowerCase();


        row.innerHTML = `

            <div class="signal-main">

                <span class="signal-name">
                    ${signal.feature}
                </span>

                <span class="signal-reason">
                    ${signal.reason}
                </span>

            </div>

            <span class="signal-impact ${impactClass}">
                ${signal.impact}
            </span>

        `;


        container.appendChild(row);
    });
}


// ============================================================
// FEATURE IMPORTANCE
// ============================================================

function updateFeatures(features) {

    if (!featureContainer)
        return;


    featureContainer.innerHTML = "";


    const sorted =
        Object.entries(features)
            .sort(
                (a, b) => b[1] - a[1]
            );


    sorted.forEach(([name, value]) => {

        const row =
            document.createElement("div");


        row.className =
            "feature-row";


        const formatted =
            name
                .replaceAll("_", " ")
                .replace(
                    /\b\w/g,
                    c => c.toUpperCase()
                );


        row.innerHTML = `

            <div>
                <span>
                    ${formatted}
                </span>
            </div>

            <div class="bar">

                <div
                    class="bar-fill"
                    style="width:${value}%">
                </div>

            </div>

            <strong>
                ${value.toFixed(1)}%
            </strong>

        `;


        featureContainer.appendChild(row);
    });
}


// ============================================================
// WHAT-IF SIMULATOR
// ============================================================

async function runSimulation() {

    const transaction =
        getTransactionData();


    const resultBox =
        document.getElementById(
            "simulationResult"
        );


    if (!resultBox)
        return;


    resultBox.innerHTML =
        "Calculating AI impact...";


    try {

        const response =
            await fetch("/simulate", {

                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body:
                    JSON.stringify(transaction)
            });


        const result =
            await response.json();


        if (!result.success) {

            resultBox.innerHTML =
                "Simulation failed.";

            return;
        }


        resultBox.innerHTML = `

            <div class="simulation-risk">
                ${result.risk.toFixed(1)}%
            </div>

            <div class="simulation-level">
                ${result.risk_level} RISK
            </div>

            <div class="simulation-action">
                ${result.action}
            </div>

        `;

    }

    catch(error) {

        resultBox.innerHTML =
            "Unable to calculate simulation.";

        console.error(error);
    }
}


// ============================================================
// AUTO SIMULATE WHEN INPUT CHANGES
// ============================================================

const simulatorInputs =
    document.querySelectorAll(
        "#transactionForm input"
    );


simulatorInputs.forEach(input => {

    input.addEventListener(
        "change",
        runSimulation
    );

});