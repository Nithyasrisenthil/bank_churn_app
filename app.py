from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model ONLY
model = joblib.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    data = [
        float(request.form['CreditScore']),
        float(request.form['Geography']),
        float(request.form['Gender']),
        float(request.form['Age']),
        float(request.form['Tenure']),
        float(request.form['Balance']),
        float(request.form['NumOfProducts']),
        float(request.form['HasCrCard']),
        float(request.form['IsActiveMember']),
        float(request.form['EstimatedSalary'])
    ]

    final_input = np.array([data])
    prediction = model.predict(final_input)

    result = "Customer Will Churn ❌" if prediction[0] == 1 else "Customer Will Not Churn ✅"
    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)

