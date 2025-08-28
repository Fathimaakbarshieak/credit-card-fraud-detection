from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load the Isolation Forest model and scaler
scaler = joblib.load("model/scaler1.pkl")
model = joblib.load("model/fraud_model1.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = request.form["features"]

        # Accept comma, space, or tab separated values
        raw_values = features.replace('\t', ',').replace(' ', ',').split(',')
        raw_values = [float(val.strip()) for val in raw_values if val.strip() != '']

        if len(raw_values) == 29:
            raw_values.append(0.0)  # Add dummy 30th feature
        elif len(raw_values) != 30:
            return render_template("index.html", prediction_text="❌ Please enter 29 or 30 feature values.")

        data = np.array(raw_values).reshape(1, -1)

        # Optional: Scale the data if the model was trained on scaled features
        scaled_data = scaler.transform(data)

        # Predict using Isolation Forest
        score = model.decision_function(scaled_data)[0]
        prediction = model.predict(scaled_data)[0]

        # Interpret result
        result = "✅ Legitimate Transaction" if prediction == 1 else "⚠️ Fraud Detected!"
        return render_template("index.html", prediction_text=result)

    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {e}")

if __name__ == "__main__":
    app.run(debug=True)
