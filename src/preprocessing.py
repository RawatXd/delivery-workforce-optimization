import pandas as pd

PLACEHOLDERS = ["nan", "", "none", "null"]


def load_and_clean(path):
    """Load the raw delivery CSV and return a cleaned DataFrame."""
    df = pd.read_csv(path)

    # Replace text placeholders with real missing values
    for col in df.select_dtypes(include="object").columns:
        mask = df[col].astype(str).str.strip().str.lower().isin(PLACEHOLDERS)
        df.loc[mask, col] = pd.NA

    # Strip stray spaces from text columns (e.g. 'Urban ')
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    # Convert target like '(min) 24' to a number
    df["Time_taken(min)"] = (
        df["Time_taken(min)"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    )

    # Build order timestamp and hour
    df["order_datetime"] = pd.to_datetime(
        df["Order_Date"] + " " + df["Time_Orderd"],
        format="%d-%m-%Y %H:%M:%S",
        errors="coerce",
    )
    df["order_hour"] = df["order_datetime"].dt.hour

    return df
    