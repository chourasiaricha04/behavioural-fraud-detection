
import sqlite3
import json
import os
import sys
import joblib
import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


DATABASE = "data/fraud_detection.db"
MODEL_DIR = "models"

FEATURES = [
    "dwell_mean",
    "dwell_std",
    "dwell_median",
    "flight_mean",
    "flight_std",
    "flight_median",
    "typing_duration",
    "characters_per_minute"
]


def load_user_samples(username):

    connection = sqlite3.connect(DATABASE)

    user = connection.execute(
        "SELECT id FROM users WHERE username = ?",
        (username,)
    ).fetchone()

    if user is None:
        connection.close()
        raise ValueError("User not found.")

    rows = connection.execute(
        """
        SELECT features_json
        FROM enrollment_samples
        WHERE user_id = ?
        """,
        (user[0],)
    ).fetchall()

    connection.close()

    samples = []

    for row in rows:
        features = json.loads(row[0])
        samples.append([features[key] for key in FEATURES])

    return np.array(samples, dtype=float)


def train_model(username):

    X = load_user_samples(username)

    print("\nUser:", username)
    print("Training samples:", len(X))

    if len(X) < 5:
        raise ValueError(
            "At least five enrollment samples are required."
        )

    if not np.isfinite(X).all():
        raise ValueError("Dataset contains invalid values.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=100,
        contamination="auto",
        random_state=42
    )

    model.fit(X_scaled)

    os.makedirs(MODEL_DIR, exist_ok=True)

    artifact = {
        "username": username,
        "features": FEATURES,
        "scaler": scaler,
        "model": model,
        "training_samples": len(X)
    }

    model_path = os.path.join(
        MODEL_DIR,
        username + "_fraud_model.pkl"
    )

    joblib.dump(artifact, model_path)

    print("\nModel trained successfully!")
    print("Model saved at:", model_path)

    print("\nTraining anomaly predictions:")
    print(model.predict(X_scaled))


if __name__ == "__main__":

    username = sys.argv[1] if len(sys.argv) > 1 else "demo_user"

    try:
        train_model(username)
    except Exception as error:
        print("\nTraining failed:", error)
