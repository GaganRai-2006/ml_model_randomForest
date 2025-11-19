from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import os

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.dirname(__file__))     # <-- parent folder (ml_model)
MODEL_PATH = os.path.join(BASE_DIR, "best_rider_model.joblib")

model = joblib.load(MODEL_PATH)
# Load model


class FeatureRequest(BaseModel):
    features: list   # <-- single feature vector of length 20

@app.post("/predict")
def predict_rider(data: FeatureRequest):
    X = np.array(data.features).reshape(1, -1)
    prediction = int(model.predict(X)[0])

    return {"best_rider_index": prediction}





