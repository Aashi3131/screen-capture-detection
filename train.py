import os
import cv2
import joblib
import numpy as np

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

from features import (
    preprocess,
    color_features,
    sharpness_feature,
    edge_density_feature,
    fft_feature,
    texture_feature
)

def extract_all_features(image_path):
    rgb, gray = preprocess(image_path)
    features = np.concatenate([
        color_features(rgb),
        sharpness_feature(gray),
        edge_density_feature(gray),
        fft_feature(gray),
        texture_feature(gray)
    ])
    return features

X = []
y = []

dataset = "dataset"

classes = {
    "real":0,
    "screen":1
}

for folder, label in classes.items():
    folder_path = os.path.join(dataset, folder)
    for file in os.listdir(folder_path):
        path = os.path.join(folder_path, file)
        try:
            features = extract_all_features(path)
            X.append(features)
            y.append(label)
        except Exception as e:
            print(f"Skipping {file}: {e}")

X = np.array(X)
y = np.array(y)

print(X.shape)
print(y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = SVC(
    kernel="linear",
    C=2,
    probability=True,
    random_state=42
)
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test,pred))

joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")