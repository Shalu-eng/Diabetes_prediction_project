from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load saved model pipeline
pipeline = joblib.load("diabetes_pipeline.pkl")
model = pipeline["model"]

# Label mapping for friendly output
label_map = {
    "Y": "Diabetic",
    "P": "Possible Diabetes",
    "N": "Not Diabetic"
}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # 1️⃣ Read and manually encode gender
        gender_raw = request.form.get("gender", "").strip().upper()
        if gender_raw == "F":
            gender_encoded = 0
        elif gender_raw == "M":
            gender_encoded = 1
        else:
            return render_template("index.html", prediction_text="Invalid gender input.")

        # 2️⃣ Read numeric inputs
        age = float(request.form.get("age", 0))
        urea = float(request.form.get("urea", 0))
        cr = float(request.form.get("cr", 0))
        hba1c = float(request.form.get("hba1c", 0))
        chol = float(request.form.get("chol", 0))
        tg = float(request.form.get("tg", 0))
        hdl = float(request.form.get("hdl", 0))
        ldl = float(request.form.get("ldl", 0))
        vldl = float(request.form.get("vldl", 0))
        bmi = float(request.form.get("bmi", 0))

        # 3️⃣ Build input in the same order as training
        input_vector = np.array([[gender_encoded, age, urea, cr, hba1c,
                                  chol, tg, hdl, ldl, vldl, bmi]])

        # 4️⃣ Make prediction
        prediction_label = model.predict(input_vector)[0]
        result_text = label_map.get(prediction_label, "Unknown")

        # 5️⃣ Get prediction probabilities (optional)
        probs = model.predict_proba(input_vector)[0]
        class_prob_dict = dict(zip(model.classes_, probs))
        prob_str = ", ".join(
            f"{label_map.get(c, '?')}: {class_prob_dict[c]*100:.1f}%"
            for c in model.classes_
        )

        # 6️⃣ Final display
        display = f"{result_text} ({prob_str})"

    except Exception as e:
        display = f"Error during prediction: {e}"

    return render_template("index.html", prediction_text=display)

if __name__ == "__main__":
    app.run(debug=True)
