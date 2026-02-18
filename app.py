from flask import Flask, render_template, request
import numpy as np
import joblib
from PIL import Image, ImageOps

# Load trained model and scaler
model = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["file"]

    if not file:
        return render_template("index.html", prediction="No file uploaded")

    # Open and convert
    img = Image.open(file).convert("L")

    # IMPORTANT: Do NOT resize if already 28x28
    if img.size != (28, 28):
        img = img.resize((28, 28))

    # Convert to numpy
    img_array = np.array(img).astype("float64")

    # Flatten
    img_array = img_array.reshape(1, -1)

    # Apply SAME scaler used in training
    img_array_scaled = scaler.transform(img_array)

    # Predict
    prediction = model.predict(img_array_scaled)

    return render_template("index.html", prediction=int(prediction[0]))


if __name__ == "__main__":
    app.run(debug=True)
