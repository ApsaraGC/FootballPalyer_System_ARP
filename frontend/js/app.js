
// =============================================
// FOOTBALL PLAYER RATING SYSTEM
// Frontend - Flask API Integration
// =============================================

const API_BASE_URL = "";

const FEATURES = [
    "age",
    "potential",
    "value_eur",
    "wage_eur",
    "pace",
    "shooting",
    "passing",
    "dribbling",
    "defending",
    "physic",
    "height_cm",
    "weight_kg"
];

const ATTRIBUTE_FEATURES = [
    "pace",
    "shooting",
    "passing",
    "dribbling",
    "defending",
    "physic"
];


// =============================================
// HTML ELEMENTS
// =============================================

const predictionForm = document.getElementById("prediction-form");
const predictButton = document.getElementById("predict-button");
const resetButton = document.getElementById("reset-button");

const apiStatus = document.getElementById("api-status");
const errorMessage = document.getElementById("error-message");

const resultSection = document.getElementById("result-section");
const predictedRating = document.getElementById("predicted-rating");
const resultMessage = document.getElementById("result-message");


// =============================================
// DISPLAY ERROR AND WARNING MESSAGES
// =============================================

function showError(message) {
    errorMessage.textContent = message;
    errorMessage.style.display = "block";
    errorMessage.style.background = "#fee2e2";
    errorMessage.style.color = "#991b1b";
    errorMessage.style.border = "1px solid #fecaca";
}

function showWarning(message) {
    errorMessage.textContent = message;
    errorMessage.style.display = "block";
    errorMessage.style.background = "#fef3c7";
    errorMessage.style.color = "#92400e";
    errorMessage.style.border = "1px solid #fcd34d";
}

function clearError() {
    errorMessage.textContent = "";
    errorMessage.style.display = "none";
    errorMessage.style.background = "";
    errorMessage.style.color = "";
    errorMessage.style.border = "";
}


// =============================================
// CHECK FLASK API CONNECTION
// =============================================

async function checkAPIConnection() {
    try {
        const response = await fetch(`${API_BASE_URL}/api/health`);

        if (!response.ok) {
            throw new Error("API is unavailable.");
        }

        const data = await response.json();

        apiStatus.textContent = "API Connected";
        apiStatus.style.background = "#d1fae5";
        apiStatus.style.color = "#065f46";

        console.log("API connection successful:", data);

    } catch (error) {
        apiStatus.textContent = "API Disconnected";
        apiStatus.style.background = "#fee2e2";
        apiStatus.style.color = "#991b1b";

        console.error("API connection failed:", error);
    }
}


// =============================================
// COLLECT PLAYER INPUT
// =============================================

function collectPlayerData() {
    const playerData = {};

    FEATURES.forEach(feature => {
        const input = document.getElementById(feature);

        if (!input) {
            throw new Error(`Input field not found: ${feature}`);
        }

        const value = input.value.trim();

        // Blank values are accepted for median imputation.
        playerData[feature] = value === "" ? null : Number(value);
    });

    return playerData;
}


// =============================================
// VALIDATE PLAYER INPUT
// =============================================

function validatePlayerData(playerData) {

    const hasAtLeastOneValue = FEATURES.some(
        feature => playerData[feature] !== null
    );

    if (!hasAtLeastOneValue) {
        return "Please enter at least one player attribute before predicting.";
    }

    const ranges = {
        age: [16, 54],
        potential: [40, 95],
        value_eur: [0, Infinity],
        wage_eur: [0, Infinity],
        pace: [0, 100],
        shooting: [0, 100],
        passing: [0, 100],
        dribbling: [0, 100],
        defending: [0, 100],
        physic: [0, 100],
        height_cm: [130, 220],
        weight_kg: [30, 150]
    };

    for (const feature of FEATURES) {
        const value = playerData[feature];

        if (value === null) {
            continue;
        }

        if (!Number.isFinite(value)) {
            return `${feature} must contain a valid number.`;
        }

        const [minimum, maximum] = ranges[feature];

        if (value < minimum) {
            return `${feature} must be at least ${minimum}.`;
        }

        if (value > maximum) {
            return `${feature} must not exceed ${maximum}.`;
        }
    }

    return null;
}


// =============================================
// CHECK MISSING PLAYER ATTRIBUTES
// =============================================

function checkMissingAttributes(playerData) {

    const enteredCount = FEATURES.filter(
        feature => playerData[feature] !== null
    ).length;

    const missingCount = FEATURES.length - enteredCount;

    if (enteredCount <= 5) {
        showWarning(
            `Warning: Only ${enteredCount} of 12 attributes were entered. ` +
            `${missingCount} attributes will be filled using median imputation. ` +
            "The prediction may be less reliable."
        );

    } else if (enteredCount < 12) {
        showWarning(
            `Warning: ${missingCount} of 12 attributes are missing. ` +
            "Median imputation will be used for these values. " +
            "Providing more attributes may improve prediction reliability."
        );
    }
}


// =============================================
// SEND PREDICTION REQUEST TO FLASK
// =============================================

async function predictPlayer(playerData) {

    const response = await fetch(`${API_BASE_URL}/api/predict`, {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify(playerData)
    });

    let data;

    try {
        data = await response.json();
    } catch {
        throw new Error("The server returned an invalid response.");
    }

    if (!response.ok) {
        throw new Error(data.message || "Prediction request failed.");
    }

    return data;
}


// =============================================
// DISPLAY PLAYER ATTRIBUTE BARS
// =============================================

function displayAttributes(playerData) {

    ATTRIBUTE_FEATURES.forEach(attribute => {

        const value = playerData[attribute];

        const valueElement = document.getElementById(
            `${attribute}-value`
        );

        const barElement = document.getElementById(
            `${attribute}-bar`
        );

        if (!valueElement || !barElement) {
            console.error(`Attribute display elements missing: ${attribute}`);
            return;
        }

        if (value === null) {
            valueElement.textContent = "N/A";
            barElement.style.width = "0%";
            return;
        }

        valueElement.textContent = value.toFixed(1);
        barElement.style.width = `${value}%`;
    });
}


// =============================================
// PLAYER ATTRIBUTE RADAR CHART
// =============================================

function displayRadarChart(playerData) {

    const container = document.getElementById("attribute-radar-chart");

    if (!container) {
        console.error("Radar chart container not found.");
        return;
    }

    const attributes = [
        { key: "pace", label: "Pace" },
        { key: "shooting", label: "Shooting" },
        { key: "passing", label: "Passing" },
        { key: "dribbling", label: "Dribbling" },
        { key: "defending", label: "Defending" },
        { key: "physic", label: "Physical" }
    ];

    const values = attributes.map(item => {
        const value = playerData[item.key];

        return value === null
            ? null
            : Math.max(0, Math.min(100, value));
    });

    const centerX = 200;
    const centerY = 165;
    const radius = 105;
    const labelRadius = 135;
    const angleStep = (2 * Math.PI) / attributes.length;

    function getPoint(value, index, distance = radius) {

        const angle = -Math.PI / 2 + index * angleStep;
        const position = (value / 100) * distance;

        return {
            x: centerX + position * Math.cos(angle),
            y: centerY + position * Math.sin(angle)
        };
    }

    // Radar grid.
    const grid = [25, 50, 75, 100].map(level => {

        const points = attributes.map((item, index) => {

            const point = getPoint(level, index);

            return `${point.x},${point.y}`;

        }).join(" ");

        return `
            <polygon points="${points}"
                fill="none"
                stroke="#dce6df"
                stroke-width="1"/>
        `;

    }).join("");

    // Radar axes.
    const axes = attributes.map((item, index) => {

        const point = getPoint(100, index);

        return `
            <line
                x1="${centerX}"
                y1="${centerY}"
                x2="${point.x}"
                y2="${point.y}"
                stroke="#c8d8ce"
                stroke-width="1"/>
        `;

    }).join("");

    // Draw the player's polygon only when all six values exist.
    const allValuesAvailable = values.every(value => value !== null);

    const dataPoints = allValuesAvailable
        ? values.map((value, index) => {
            const point = getPoint(value, index);
            return `${point.x},${point.y}`;
        }).join(" ")
        : "";

    const playerPolygon = allValuesAvailable
        ? `
            <polygon
                points="${dataPoints}"
                fill="rgba(23, 107, 72, 0.20)"
                stroke="#176b48"
                stroke-width="2.5"/>
        `
        : "";

    // Attribute labels.
    const labels = attributes.map((item, index) => {

        const point = getPoint(100, index, labelRadius);

        let anchor = "middle";

        if (point.x < centerX - 10) anchor = "end";
        if (point.x > centerX + 10) anchor = "start";

        return `
            <text
                x="${point.x}"
                y="${point.y}"
                text-anchor="${anchor}"
                dominant-baseline="middle"
                font-size="12"
                fill="#40564a">
                ${item.label}
            </text>
        `;

    }).join("");

    // Attribute points.
    const valuePoints = values.map((value, index) => {

        if (value === null) return "";

        const point = getPoint(value, index);

        return `
            <circle
                cx="${point.x}"
                cy="${point.y}"
                r="4"
                fill="#176b48"/>
        `;

    }).join("");

    const missingMessage = allValuesAvailable
        ? ""
        : `
            <text
                x="200"
                y="180"
                text-anchor="middle"
                font-size="12"
                fill="#68766e">
                Some attributes are missing
            </text>
        `;

    container.innerHTML = `
        <svg
            viewBox="0 0 400 340"
            width="100%"
            role="img"
            aria-label="Radar chart showing six player attributes">

            ${grid}
            ${axes}
            ${playerPolygon}
            ${valuePoints}
            ${labels}
            ${missingMessage}

        </svg>
    `;
}


// =============================================
// SHAP FEATURE IMPORTANCE CHART
// =============================================

function displayShapImportanceChart() {

    const container = document.getElementById("shap-importance-chart");

    if (!container) {
        console.error("SHAP chart container not found.");
        return;
    }

    // Mean absolute SHAP values from the trained Random Forest analysis.
    const shapValues = [
        { feature: "Market Value", value: 3.91996 },
        { feature: "Age", value: 1.86764 },
        { feature: "Potential", value: 0.97160 },
        { feature: "Weekly Wage", value: 0.47758 },
        { feature: "Defending", value: 0.30896 }
    ];

    const maxValue = Math.max(
        ...shapValues.map(item => item.value)
    );

    container.innerHTML = shapValues.map(item => {

        const percentage = (item.value / maxValue) * 100;

        return `
            <div class="shap-row">

                <div class="shap-label">
                    <span>${item.feature}</span>
                    <strong>${item.value.toFixed(3)}</strong>
                </div>

                <div class="shap-bar-track">

                    <div
                        class="shap-bar"
                        style="width: ${percentage}%">
                    </div>

                </div>

            </div>
        `;

    }).join("");
}


// =============================================
// DISPLAY OVERALL RATING PROGRESS BAR
// =============================================

function displayRatingProgress(rating) {

    const ratingProgressFill =
        document.getElementById("rating-progress-fill");

    const ratingProgressLabel =
        document.getElementById("rating-progress-label");

    if (!ratingProgressFill || !ratingProgressLabel) {
        console.error("Rating progress elements not found.");
        return;
    }

    const progress = Math.max(0, Math.min(100, rating));

    ratingProgressFill.style.width = `${progress}%`;

    ratingProgressLabel.textContent =
        `${rating.toFixed(2)} / 100`;
}


// =============================================
// DISPLAY PREDICTION RESULT
// =============================================

function displayPrediction(data, playerData) {

    if (
        typeof data.predicted_overall !== "number" ||
        !Number.isFinite(data.predicted_overall) ||
        data.predicted_overall < 0 ||
        data.predicted_overall > 100
    ) {
        throw new Error("The server returned an invalid prediction value.");
    }

    if (!playerData) {
        throw new Error("Player input data is unavailable.");
    }

    // Display predicted overall rating.
    predictedRating.textContent =
        data.predicted_overall.toFixed(2);

    // Display prediction message.
    resultMessage.textContent =
        data.message || "Prediction completed successfully.";

    // Update overall rating progress bar.
    displayRatingProgress(data.predicted_overall);

    // Display six player attribute bars.
    displayAttributes(playerData);

    // Display radar chart.
    displayRadarChart(playerData);

    // Show prediction result section.
    resultSection.hidden = false;

    resultSection.scrollIntoView({
        behavior: "smooth",
        block: "center"
    });
}


// =============================================
// FORM SUBMISSION
// =============================================

predictionForm.addEventListener("submit", async function(event) {

    event.preventDefault();

    clearError();

    resultSection.hidden = true;

    try {

        const playerData = collectPlayerData();

        const validationError = validatePlayerData(playerData);

        if (validationError) {
            showError(validationError);
            return;
        }

        // Show warning if some attributes are missing.
        checkMissingAttributes(playerData);

        predictButton.disabled = true;
        predictButton.textContent = "Predicting...";

        // Request prediction from Flask API.
        const result = await predictPlayer(playerData);

        // Display prediction and visualisations.
        displayPrediction(result, playerData);

    } catch (error) {

        console.error("Prediction error:", error);

        showError(
            error.message === "Failed to fetch"
                ? "Cannot connect to Flask. Please check that the backend is running."
                : error.message
        );

    } finally {

        predictButton.disabled = false;
        predictButton.textContent = "Predict Overall Rating";

    }
});


// =============================================
// RESET FORM
// =============================================

resetButton.addEventListener("click", function() {

    predictionForm.reset();

    clearError();

    resultSection.hidden = true;

    predictedRating.textContent = "--";
    resultMessage.textContent = "";

    // Reset overall rating progress bar.
    const ratingProgressFill =
        document.getElementById("rating-progress-fill");

    const ratingProgressLabel =
        document.getElementById("rating-progress-label");

    if (ratingProgressFill && ratingProgressLabel) {

        ratingProgressFill.style.width = "0%";

        ratingProgressLabel.textContent = "0 / 100";

    }

    // Clear all attribute bars.
    ATTRIBUTE_FEATURES.forEach(attribute => {

        const valueElement = document.getElementById(
            `${attribute}-value`
        );

        const barElement = document.getElementById(
            `${attribute}-bar`
        );

        if (valueElement) {
            valueElement.textContent = "--";
        }

        if (barElement) {
            barElement.style.width = "0%";
        }

    });

    // Clear radar chart until next prediction.
    const radarContainer =
        document.getElementById("attribute-radar-chart");

    if (radarContainer) {

        radarContainer.innerHTML = `
            <p class="chart-placeholder">
                Make a prediction to view the radar chart.
            </p>
        `;

    }

});


// =============================================
// INITIALISE FRONTEND
// =============================================

document.addEventListener("DOMContentLoaded", function() {

    checkAPIConnection();

    // Display SHAP feature importance when the page loads.
    displayShapImportanceChart();

});
