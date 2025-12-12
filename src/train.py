import os
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE  # optional, installed via imbalanced-learn

from src.data_load import load_data
from src.preprocess import add_features, build_preprocessor

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def train(
    csv_path="data/synthetic_flight_delay_dataset_v2.csv",
    model_out_path="models/model_v1.joblib",
    metadata_out_path="models/model_v1_metadata.json",
    use_smote=False,
):
    # 1) Load and prepare data
    df = load_data(csv_path)
    df = add_features(df)

    # select features used for training (must match preprocess CAT/NUM lists)
    X = df[[
        "airline", "origin", "destination",
        "day_of_week", "sched_dep_min", "sched_arr_min",
        "duration_min", "distance_km"
    ]].copy()
    y = df["delayed"].astype(int).copy()

    # 2) Train / test split (stratify to preserve class balance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED
    )

    # 3) Build preprocessing + model pipeline
    preprocessor = build_preprocessor()
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=300,
        random_state=RANDOM_SEED,
        early_stopping=True,
        n_iter_no_change=10,
    )
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("mlp", mlp)
    ])

    # 4) Optional: handle imbalance using SMOTE on the numeric-encoded features.
    #    We must first fit the preprocessor on X_train to create numeric array for SMOTE,
    #    then resample, and finally fit the pipeline's mlp on the resampled data.
    if use_smote:
        # Fit transformer to training set and transform to numeric numpy array
        X_train_trans = preprocessor.fit_transform(X_train)
        sm = SMOTE(random_state=RANDOM_SEED)
        X_res, y_res = sm.fit_resample(X_train_trans, y_train.values)
        # Fit MLP directly on resampled arrays (skip pipeline fit which would re-run preprocessor)
        mlp.fit(X_res, y_res)
        # attach fitted preprocessor + mlp into a pipeline object for inference
        pipeline = Pipeline([("preprocessor", preprocessor), ("mlp", mlp)])
    else:
        # Fit the entire pipeline end-to-end using original X_train (preprocessor inside pipeline)
        pipeline.fit(X_train, y_train)

    # 5) Evaluate on test set
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") else None

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, digits=4)
    cm = confusion_matrix(y_test, y_pred)

    print(f"Test accuracy: {acc:.4f}")
    print("\nClassification report:\n", report)
    print("\nConfusion matrix:\n", cm)

    # 6) Save the pipeline (preprocessor + model) and metadata
    os.makedirs(os.path.dirname(model_out_path), exist_ok=True)
    joblib.dump(pipeline, model_out_path)

    metadata = {
        "model_file": model_out_path,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "random_seed": RANDOM_SEED,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "accuracy": float(acc),
        "use_smote": bool(use_smote),
        "classifier": "MLPClassifier",
        "hidden_layer_sizes": (64, 32),
    }
    with open(metadata_out_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved model to: {model_out_path}")
    print(f"Saved metadata to: {metadata_out_path}")
    return pipeline, (X_test, y_test)


if __name__ == "__main__":
    # Default run (no SMOTE). To use SMOTE set use_smote=True
    train()
