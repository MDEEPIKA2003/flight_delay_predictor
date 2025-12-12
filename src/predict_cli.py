# src/predict_cli.py
# Interactive CLI predictor for flight delay.
# Run with: python -m src.predict_cli

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # disable TF logs

import json
import joblib
import pandas as pd
import numpy as np

# ---------- Input parsing helpers ----------

def parse_time_to_min(s: str) -> int:
    s = s.strip()
    if s.isdigit():
        val = int(s)
        if 0 <= val < 1440:
            return val
        raise ValueError("Minutes must be 0–1439")
    if ":" in s:
        h, m = s.split(":")
        h, m = int(h), int(m)
        if 0 <= h < 24 and 0 <= m < 60:
            return h * 60 + m
        raise ValueError("Invalid HH:MM time")
    raise ValueError("Enter time as HH:MM or minutes")

def parse_day(s: str) -> int:
    s = s.strip().lower()
    days = {
        "mon":0,"monday":0,
        "tue":1,"tuesday":1,
        "wed":2,"wednesday":2,
        "thu":3,"thursday":3,
        "fri":4,"friday":4,
        "sat":5,"saturday":5,
        "sun":6,"sunday":6
    }
    if s.isdigit():
        v = int(s)
        if 0 <= v <= 6:
            return v
        raise ValueError("Day must be 0–6")
    if s in days:
        return days[s]
    raise ValueError("Unknown day name")

# ---------- Model loading ----------

def load_models():
    meta = None
    meta_path = "models/model_v1_metadata.json"
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)

    # Try Keras model first
    try:
        from tensorflow.keras.models import load_model
        model_path = "models/keras_flight_delay_model.h5"
        preproc_path = "models/keras_preprocessor.pkl"

        if os.path.exists(model_path) and os.path.exists(preproc_path):
            pre = joblib.load(preproc_path)
            model = load_model(model_path, compile=False)   # FIXED: no warning
            return "keras", model, pre, meta
    except Exception:
        pass

    # Try sklearn pipeline
    if os.path.exists("models/model_v1.joblib"):
        pipeline = joblib.load("models/model_v1.joblib")
        return "sklearn", pipeline, None, meta

    raise FileNotFoundError("No model found in models/ folder.")

# ---------- Input → DataFrame ----------

def make_input_df(d):
    cols = [
        "airline","origin","destination",
        "day_of_week","sched_dep_min","sched_arr_min",
        "duration_min","distance_km"
    ]
    return pd.DataFrame([{c: d[c] for c in cols}])

# ---------- Interactive input ----------

def interactive_prompt():
    print("Enter flight details")

    try:
        airline = input("Airline [AirB]: ").strip() or "AirB"
        origin = input("Origin [JFK]: ").strip() or "JFK"
        destination = input("Destination [LAX]: ").strip() or "LAX"
        day = parse_day(input("Day (0–6 or name) [4]: ").strip() or "4")
        dep = parse_time_to_min(input("Departure time [17:00]: ").strip() or "17:00")
        arr = parse_time_to_min(input("Arrival time [21:00]: ").strip() or "21:00")

        duration_raw = input("Duration minutes (blank = auto) []: ").strip()
        if duration_raw == "":
            dur = (arr - dep) % 1440
            if dur == 0:
                dur = 60
            duration = dur
        else:
            duration = int(duration_raw)

        distance = int(input("Distance km [1800]: ").strip() or "1800")

    except Exception as e:
        print("Invalid input:", e)
        return None

    return {
        "airline": airline,
        "origin": origin,
        "destination": destination,
        "day_of_week": day,
        "sched_dep_min": dep,
        "sched_arr_min": arr,
        "duration_min": duration,
        "distance_km": distance
    }

# ---------- Main ----------

def main():
    model_type, model, pre, meta = load_models()

    print(f"Loaded model: {model_type}")
    if meta and "accuracy" in meta:
        print(f"Stored accuracy: {meta['accuracy']}")

    data = interactive_prompt()
    if data is None:
        return

    df = make_input_df(data)

    if model_type == "keras":
        Xp = pre.transform(df)
        proba = float(model.predict(Xp, verbose=0)[0])
    else:
        proba = float(model.predict_proba(df)[:,1][0])

    pred = "delayed" if proba >= 0.5 else "on-time"

    print("\nPrediction:")
    print(f"  {pred}   (delay probability = {proba:.4f})")

    if meta and "accuracy" in meta:
        print(f"Model accuracy: {meta['accuracy']}")

if __name__ == "__main__":
    main()
