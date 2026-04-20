"""
detector.py
-----------
MAD-based anomaly detection with weekday/weekend baseline split.
"""

import pandas as pd


def detect_anomalies_mad_weekend_split(
    df: pd.DataFrame,
    date_col: str = "date",
    value_col: str = "value",
    window_week: int = 35,
    window_weekend: int = 42,
    threshold: float = 3.5,
    min_baseline: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Detects anomalies using Modified Z-Score (MAD method) with separate
    rolling baselines for weekdays and weekends.

    Parameters
    ----------
    df            : DataFrame with at least [date_col, value_col]
    date_col      : Name of the date column
    value_col     : Name of the numeric KPI column
    window_week   : Look-back window (days) for weekday baseline
    window_weekend: Look-back window (days) for weekend baseline
    threshold     : Modified Z-score threshold to flag anomalies (default 3.5)
    min_baseline  : Minimum number of baseline points required

    Returns
    -------
    results_df   : All rows with Z-scores and anomaly flags
    anomalies_df : Subset where Anomaly == True
    """

    df = df[[date_col, value_col]].copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[date_col, value_col]).sort_values(date_col).reset_index(drop=True)
    df["is_weekend"] = df[date_col].dt.weekday >= 5

    def _get_baseline(today_row: pd.Series, current_date: pd.Timestamp) -> pd.DataFrame:
        if bool(today_row["is_weekend"]):
            start_date = current_date - pd.Timedelta(days=window_weekend)
            return df[
                (df[date_col] >= start_date) &
                (df[date_col] < current_date) &
                (df["is_weekend"])
            ]
        else:
            start_date = current_date - pd.Timedelta(days=window_week)
            return df[
                (df[date_col] >= start_date) &
                (df[date_col] < current_date) &
                (~df["is_weekend"])
            ]

    results = []

    for i, current_date in enumerate(df[date_col]):
        today_row = df.loc[i]
        baseline = _get_baseline(today_row, current_date)

        if baseline.empty or len(baseline) < min_baseline:
            results.append({
                "date": current_date,
                "value": today_row[value_col],
                "baseline_median": None,
                "Z score": None,
                "Anomaly": None,
                "Anomaly Type": None,
                "status": "Insufficient baseline data"
            })
            continue

        median = baseline[value_col].median()
        mad = (baseline[value_col] - median).abs().median()

        if mad == 0 or pd.isna(mad):
            results.append({
                "date": current_date,
                "value": today_row[value_col],
                "baseline_median": median,
                "Z score": None,
                "Anomaly": None,
                "Anomaly Type": None,
                "status": "MAD is zero"
            })
            continue

        today_value = today_row[value_col]
        mod_z = 0.6745 * (today_value - median) / mad

        is_anomaly = abs(mod_z) > threshold
        anomaly_type = (
            "Spike" if (is_anomaly and mod_z > 0) else
            "Drop"  if (is_anomaly and mod_z < 0) else
            "None"
        )

        results.append({
            "date": current_date,
            "value": today_value,
            "baseline_median": median,
            "Z score": mod_z,
            "Anomaly": is_anomaly,
            "Anomaly Type": anomaly_type,
            "status": "Processed"
        })

    results_df = pd.DataFrame(results)
    anomalies_df = results_df[results_df["Anomaly"] == True].copy()

    return results_df, anomalies_df
