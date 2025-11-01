from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib
import os

app = Flask(__name__)
MODEL_PATH = "model.pkl"


# =============================
# 🎯 TRAIN MOCK MODEL (if not exists)
# =============================
def train_mock_model():
    np.random.seed(42)
    n_samples = 200
    data = {
        "area_hectare": np.random.uniform(0.5, 10, n_samples),
        "soil_ph": np.random.uniform(5.5, 8.0, n_samples),
        "soil_nitrogen": np.random.uniform(0, 100, n_samples),
        "soil_phosphorus": np.random.uniform(0, 100, n_samples),
        "soil_potassium": np.random.uniform(0, 100, n_samples),
        "avg_temperature": np.random.uniform(15, 40, n_samples),
        "avg_humidity": np.random.uniform(30, 90, n_samples),
        "total_rainfall": np.random.uniform(200, 1000, n_samples),
        "seed_type": np.random.randint(1, 4, n_samples),
    }
    df = pd.DataFrame(data)
    df["yield"] = (
        1.5 * df["area_hectare"]
        + 0.3 * df["soil_nitrogen"]
        + 0.2 * df["soil_phosphorus"]
        + 0.1 * df["soil_potassium"]
        + 0.4 * df["avg_temperature"]
        - 0.2 * df["avg_humidity"]
        + 0.1 * df["total_rainfall"]
        + np.random.normal(0, 10, n_samples)
    )
    X = df.drop("yield", axis=1)
    y = df["yield"]
    model = LinearRegression().fit(X, y)
    joblib.dump(model, MODEL_PATH)
    print("✅ Mock model trained and saved successfully!")


if not os.path.exists(MODEL_PATH):
    train_mock_model()

model = joblib.load(MODEL_PATH)


# =============================
# 🌾 LOCAL AI-LIKE TIP GENERATOR
# =============================
def generate_local_tips(data, predicted_yield):
    tips = []

    # Soil pH check
    if data["soil_ph"] < 6.0:
        tips.append("Increase soil pH using lime or organic compost.")
    elif data["soil_ph"] > 7.5:
        tips.append("Reduce soil pH slightly by adding sulfur-based fertilizers.")
    else:
        tips.append(
            "Your soil pH is optimal for most crops — maintain with organic matter."
        )

    # Nitrogen levels
    if data["soil_nitrogen"] < 30:
        tips.append(
            "Apply nitrogen-rich fertilizers or use green manure to boost soil fertility."
        )
    elif data["soil_nitrogen"] > 80:
        tips.append("Avoid excessive nitrogen to prevent nutrient imbalance.")

    # Rainfall
    if data["total_rainfall"] < 400:
        tips.append("Consider using drip irrigation to conserve water.")
    elif data["total_rainfall"] > 800:
        tips.append("Ensure proper drainage to prevent waterlogging.")

    # Temperature
    if data["avg_temperature"] > 35:
        tips.append(
            "Use heat-tolerant crop varieties or increase irrigation frequency."
        )

    # Seed type suggestion
    if data["seed_type"] == 1:
        tips.append("Hybrid seeds may increase yield potential for your soil type.")
    elif data["seed_type"] == 2:
        tips.append(
            "Maintain soil fertility with balanced organic inputs for sustained yield."
        )
    else:
        tips.append(
            "Use certified seeds for better disease resistance and consistency."
        )

    # Add yield-based suggestion
    if predicted_yield < 50:
        tips.append(
            "Try intercropping or using growth-promoting microbes for higher yield."
        )
    else:
        tips.append(
            "Maintain your current practices and monitor soil nutrients regularly."
        )

    return tips[:3]  # Limit to 3 smart tips


# =============================
# 🌍 ROUTES
# =============================
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        features = pd.DataFrame(
            [
                {
                    "area_hectare": float(data["area_hectare"]),
                    "soil_ph": float(data["soil_ph"]),
                    "soil_nitrogen": float(data["soil_nitrogen"]),
                    "soil_phosphorus": float(data["soil_phosphorus"]),
                    "soil_potassium": float(data["soil_potassium"]),
                    "avg_temperature": float(data["avg_temperature"]),
                    "avg_humidity": float(data["avg_humidity"]),
                    "total_rainfall": float(data["total_rainfall"]),
                    "seed_type": int(data["seed_type"]),
                }
            ]
        )

        prediction = model.predict(features)[0]
        tips = generate_local_tips(data, prediction)

        return jsonify({"predicted_yield": round(prediction, 2), "ai_tips": tips})

    except Exception as e:
        return jsonify({"error": str(e)})


if __name__ == "__main__":
    app.run(debug=True)
