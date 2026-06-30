import sys
import joblib
import numpy as np

from features import (
    preprocess,
    color_features,
    sharpness_feature,
    edge_density_feature,
    fft_feature,
    texture_feature
)

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")


def predict(image_path):
    rgb, gray = preprocess(image_path)
    features = np.concatenate([
        color_features(rgb),
        sharpness_feature(gray),
        edge_density_feature(gray),
        fft_feature(gray),
        texture_feature(gray)
    ])

    features = features.reshape(1, -1)
    features = scaler.transform(features)
    probability = model.predict_proba(features)[0][1]
    return float(probability)

if __name__ == "__main__":
    print(predict(sys.argv[1]))