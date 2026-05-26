import os
import pandas as pd


def load_insurance_data(filepath: str) -> pd.DataFrame:
    """Loads and returns the insurance dataset with correct types."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")

    df = pd.read_csv(filepath)

    # Cast date metrics appropriately if present
    if 'TransactionMonth' in df.columns:
        df['TransactionMonth'] = pd.to_datetime(df['TransactionMonth'])

    return df
