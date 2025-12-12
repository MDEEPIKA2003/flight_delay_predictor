import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

# Categorical columns
CAT_COLS = ['airline', 'origin', 'destination']

# Numeric columns
NUM_COLS = [
    'day_of_week',
    'sched_dep_min',
    'sched_arr_min',
    'duration_min',
    'distance_km'
]

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Extract departure hour
    df['sched_dep_hour'] = (df['sched_dep_min'] // 60).astype(int)
    # Add a simple peak hour indicator (optional)
    df['is_peak'] = df['sched_dep_hour'].isin([7, 8, 17, 18]).astype(int)
    # Create route feature
    df['route'] = df['origin'] + "_" + df['destination']
    return df

def build_preprocessor():
    """
    Builds the preprocessing pipeline:
    - OneHotEncoder for categorical features
    - StandardScaler for numeric features
    """
    preprocessor = ColumnTransformer(
        transformers=[
            # Use sparse_output for modern scikit-learn versions
            ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), CAT_COLS),
            ('num', StandardScaler(), NUM_COLS),
        ]
    )
    return preprocessor

def make_pipeline():
    """
    Returns an sklearn Pipeline which includes only preprocessing.
    The model will be attached in train.py.
    """
    pre = build_preprocessor()
    return Pipeline(steps=[
        ('preprocessing', pre)
    ])
