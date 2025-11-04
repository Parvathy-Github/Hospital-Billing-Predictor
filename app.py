from flask import Flask, render_template, request
import joblib
import pandas as pd
from transforms import DateToLengthOfStay, FrequencyEncoder, DropColumns

# Load pipeline (your saved model + preprocessing)
pipeline = joblib.load("model.pkl")

# Expected input fields
RAW_INPUT_COLUMNS = [
    "Age","Gender","Blood Type","Medical Condition",
    "Date of Admission","Discharge Date",
    "Insurance Provider","Admission Type","Medication","Test Results",
    "Doctor","Hospital","Name","Room Number"
]

app = Flask(__name__)

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = {c: request.form.get(c, "") for c in RAW_INPUT_COLUMNS}

    # Convert numeric field
    try:
        data["Age"] = int(data.get("Age") or 0)
    except:
        data["Age"] = 0

    df = pd.DataFrame([data])

    try:
        prediction = pipeline.predict(df)[0]
        result = f"{prediction:,.2f}"
    except Exception as e:
        result = f"Error: {e}"

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
