import pandas as pd

# Required columns in the dataset
REQUIRED = [
    'airline',
    'origin',
    'destination',
    'day_of_week',
    'sched_dep_min',
    'sched_arr_min',
    'duration_min',
    'distance_km',
    'delayed'
]

def load_data(path: str) -> pd.DataFrame:
    # Load CSV
    df = pd.read_csv(path)

    # Check if all required columns exist
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    # Basic cleaning
    df = df.dropna(subset=REQUIRED)
    df = df[df['duration_min'] > 0]

    return df
