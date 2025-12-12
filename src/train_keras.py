import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from src.data_load import load_data
from src.preprocess import add_features, CAT_COLS, NUM_COLS

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

def build_dataset(path):
    df = load_data(path)
    df = add_features(df)

    X = df[['airline', 'origin', 'destination',
            'day_of_week', 'sched_dep_min', 'sched_arr_min',
            'duration_min', 'distance_km']]

    y = df['delayed'].astype(int)

    return X, y

def build_preprocessor():
    preprocessor = ColumnTransformer([
        ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), CAT_COLS),
        ('num', StandardScaler(), NUM_COLS)
    ])
    return preprocessor

def build_model(input_dim):
    model = Sequential([
        Dense(64, activation='relu', input_dim=input_dim),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

def train_keras(csv_path="data/synthetic_flight_delay_dataset_v2.csv"):
    X, y = build_dataset(csv_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED
    )

    pre = build_preprocessor()
    X_train_p = pre.fit_transform(X_train)
    X_test_p = pre.transform(X_test)

    model = build_model(X_train_p.shape[1])
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )

    history = model.fit(
        X_train_p,
        y_train,
        validation_split=0.2,
        epochs=50,           # <–– YOU CAN INCREASE THIS
        batch_size=64,
        callbacks=[early_stop],
        verbose=1
    )

    loss, acc = model.evaluate(X_test_p, y_test, verbose=0)
    print("Test Accuracy:", acc)

    model.save("models/keras_flight_delay_model.h5")
    joblib.dump(pre, "models/keras_preprocessor.pkl")

    print("Model + Preprocessor Saved!")
    return model, pre

if __name__ == "__main__":
    train_keras()
