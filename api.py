from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel, validator
from PIL import Image
import numpy as np
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.datasets import mnist
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from explain import to_mnist, explain_image
import matplotlib.pyplot as plt
import io
import base64
import os
from typing import List

app = FastAPI()

# Global variables
MODEL_PATH = "mnist_model.h5"
model = None

# Request/Response Models
class TrainRequest(BaseModel):
    epochs: int

class PredictionRequest(BaseModel):
    images: List[List[float]]  # List of images (either 28x28 or 784)

    @validator("images", pre=True, each_item=True)
    def check_image_shape(cls, image):
        # Allow both (28,28) and (784) but reject anything else
        if len(image) not in [28, 784]:
            raise ValueError("Each image must have 784 (flattened) or 28x28 pixels.")
        return image
    
# Utility Functions
def build_model():
    global model
    model = Sequential([
        Flatten(input_shape=(28, 28)),
        Dense(128, activation='relu'),
        Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

def load_trained_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH)
    else:
        build_model()

def train_model(epochs: int):
    global model
    load_trained_model()  # Load model if exists, otherwise build new
    # Loaded here, not at import, so starting the API does not download MNIST.
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0
    model.fit(x_train, y_train, epochs=epochs, validation_data=(x_test, y_test))
    model.save(MODEL_PATH)  # Save model after training

def predict_images(images):
    images = np.array(images, dtype=np.float32)  # Ensure it's a NumPy array

    # 🛠️ Step 1: Handle Flattened Inputs (28x28 vs. 784)
    if images.ndim == 2 and images.shape[1] == 784:  # If input is (N, 784), reshape it
        images = images.reshape(-1, 28, 28)
    elif images.ndim == 3 and images.shape[1:] == (28, 28):  # If already (N, 28, 28), do nothing
        pass
    else:
        raise ValueError(f"Invalid input shape: {images.shape}. Expected (N, 784) or (N, 28, 28).")

    # 🛠️ Step 2: Normalize Data Automatically
    images = images / 255.0  # Ensure values are between 0 and 1

    # 🛠️ Step 3: Predict and Return Output
    predictions = model.predict(images)
    return np.argmax(predictions, axis=1).tolist()

def generate_explanation(image):
    """Exact gradient x input attribution (see explain.py). Grad-CAM, used here before,
    is undefined for this Dense-only model: it has no convolutional feature maps."""
    if model is None:
        raise HTTPException(status_code=400, detail="Model is not trained. Train the model first.")
    c, attribution, logit, region_bias = explain_image(model, image)
    m = float(np.abs(attribution).max()) or 1.0
    buf = io.BytesIO()
    plt.figure(figsize=(3, 3))
    plt.imshow(attribution, cmap="bwr_r", vmin=-m, vmax=m)
    plt.axis('off')
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close()
    buf.seek(0)
    return {
        "predicted_class": c,
        "logit": logit,
        "attribution_sum": float(attribution.sum()),
        "region_bias": region_bias,
        "heatmap_png_base64": base64.b64encode(buf.getvalue()).decode("utf-8"),
    }

load_trained_model()  # serve the saved model from startup instead of a None model

# API Endpoints
@app.get("/")
def read_root():
    return {"message": "Welcome to the AI-Accelerated Deep Learning Framework!"}

@app.post("/predict/")  # Prediction API
def predict(request: PredictionRequest):
    try:
        predictions = predict_images(request.images)
        return {"predictions": predictions}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))  # Return a user-friendly message
    except Exception as e:
        raise HTTPException(status_code=500, detail="An unexpected error occurred.")

@app.post("/train/")  # Training API
def train(request: TrainRequest):
    try:
        train_model(request.epochs)
        return {"message": f"Model trained for {request.epochs} epochs."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")

@app.post("/explain/")  # Exact attribution API
@app.post("/gradcam/")  # old name, kept so existing clients keep working
async def explain_endpoint(image: UploadFile = File(...)):
    try:
        img_bytes = await image.read()
        # MNIST-style preprocessing (invert dark-on-light, crop, fit 20 px, centre of
        # mass). A plain resize got 36/90 probe digits right and an inverted one 2/90.
        img_array = to_mnist(Image.open(io.BytesIO(img_bytes)))
        result = generate_explanation(img_array)
        # "gradcam" key kept for clients of the old endpoint (same PNG).
        return {"filename": image.filename, **result, "gradcam": result["heatmap_png_base64"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explanation failed: {str(e)}")
