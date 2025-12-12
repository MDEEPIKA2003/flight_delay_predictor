# src/confusion_matrix.py
# Run with: python -m src.confusion_matrix

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.models import load_model

def load_data():
    path = "data/synthetic_flight_delay_dataset_v2.csv"
    if not os.path.exists(path):
        raise FileNotFoundError("Dataset missing: data/synthetic_flight_delay_dataset_v2.csv")
    return pd.read_csv(path)

def prepare(df):
    df["sched_dep_hour"] = (df["sched_dep_min"] // 60).astype(int)
    df["is_peak"] = df["sched_dep_hour"].isin([7,8,17,18]).astype(int)
    df["route"] = df["origin"] + "_" + df["destination"]
    return df

def main():
    df = load_data()
    df = prepare(df)

    X = df.drop("delayed", axis=1)
    y = df["delayed"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pre = joblib.load("models/keras_preprocessor.pkl")
    model = load_model("models/keras_flight_delay_model.h5", compile=False)

    Xp = pre.transform(X_test)
    y_prob = model.predict(Xp, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    cm = confusion_matrix(y_test, y_pred)

    print("Confusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

if __name__ == "__main__":
    main()
