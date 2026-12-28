import numpy as np
import pandas as pd


def metrics(y_true, y_pred):
    """Return MAE, RMSE and WAPE (%) for a forecast."""
    err = np.asarray(y_true) - np.asarray(y_pred)
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    wape = np.sum(np.abs(err)) / np.sum(np.abs(y_true)) * 100
    return {"MAE": round(mae, 3), "RMSE": round(rmse, 3), "WAPE (%)": round(wape, 2)}


def chronological_split(df, train_frac=0.70, val_frac=0.85):
    """Split a time-ordered DataFrame into train, validation and test sets."""
    df = df.sort_values("order_hour_start").reset_index(drop=True)
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * val_frac)
    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]