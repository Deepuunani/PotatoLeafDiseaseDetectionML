import cv2
import os
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

DATASET_PATH = "dataset"

data = []
labels = []

classes = {
    "Potato___Early_blight": 0,
    "Potato___Late_blight": 1,
    "Potato___healthy": 2
}

for folder in classes:

    path = os.path.join(DATASET_PATH, folder)

    for image_name in os.listdir(path):

        image_path = os.path.join(path, image_name)

        image = cv2.imread(image_path)

        if image is not None:

            image = cv2.resize(image, (64, 64))

            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

            features = gray.flatten()

            data.append(features)
            labels.append(classes[folder])

X = np.array(data)
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("Accuracy:", accuracy)

joblib.dump(model, "model.pkl")

print("Model Saved Successfully")