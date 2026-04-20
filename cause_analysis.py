"""
cause_analysis.py
-----------------
Identifies the dominant call-drop cause for each anomaly day
using an impact-score approach (impact = delta_ratio * call_volume).
"""

import pandas as pd
from detector import detect_anomalies_mad_weekend_split


def load_and_clean_cause_data(filepath: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Reads the VoLTE daily summary Excel, normalises column names,
    and returns two filtered views:
        df1 : all causes (including 'Call Answered' denominator rows)
        df2 : Call Drop causes only, excluding invalid cause_id -99
    """
    df_raw = pd.read_excel(filepath)
    df_raw.columns = (
        df_raw.columns
              .str.strip()
              .str.lower()
              .str.replace(" ", "_")
    )
    df_raw["date"] = pd.to_datetime(df_raw["date"], errors="coerce")

    cols_keep = ["date", "day_name", "cause_id", "cause_type", "cause", "cause_count"]
    df1 = df_raw[cols_keep].copy()
    df1 = df1.dropna(subset=["date", "cause_id"])
    df1 = df1[df1["cause_count"].fillna(0) >= 0]
    df1["cause_count"] = df1["cause_count"].fillna(0).astype(int)

    df2 = df1[(df1["cause_id"] != -99) & (df1["cause_type"] == "Call Drop")]

    return df1, df2


def score_causes(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    window_week: int,
    window_weekend: int,
    threshold: float,
    min_baseline: int,
    min_count_gate: int = 20,
) -> pd.DataFrame:
    """
    For every unique cause_id, computes a daily drop ratio and runs
    anomaly detection on it. Calculates an impact score:
        impact_count = (ratio - baseline_median) * call_answered_volume

    Returns a DataFrame with one row per (date, cause_id) combination.
    """
    all_scores = []

    for cause_id in df2["cause_id"].unique():
        rows = []
        for day in df2["date"].unique():
            s = df2[(df2["date"] == day) & (df2["cause_id"] == cause_id)]["cause_count"]
            den = df1[(df1["date"] == day) & (df1["cause_type"] == "Call Answered")]["cause_count"].sum()

            if s.empty:
                rows.append({"date": day, "value": None, "num": None, "den": den})
            else:
                num = s.sum()
                ratio = (num / den) if den > 0 else None
                rows.append({"date": day, "value": ratio, "num": num, "den": den})

        df_cause = pd.DataFrame(rows)

        results_df_spec, _ = detect_anomalies_mad_weekend_split(
            df_cause,
            date_col="date",
            value_col="value",
            window_week=window_week,
            window_weekend=window_weekend,
            threshold=threshold,
            min_baseline=min_baseline,
        )

        tmp = results_df_spec.merge(df_cause[["date", "value", "num", "den"]], on="date", how="left")
        tmp = tmp.rename(columns={"Z score": "cause_z", "value_x": "ratio"})
        if "ratio" not in tmp.columns and "value" in tmp.columns:
            tmp = tmp.rename(columns={"value": "ratio"})

        tmp["impact_count"] = (tmp["ratio"] - tmp["baseline_median"]) * tmp["den"]
        tmp = tmp.dropna(subset=["cause_z", "impact_count"])

        if min_count_gate > 0:
            tmp = tmp[tmp["num"].fillna(0) >= min_count_gate]

        tmp = tmp[["date", "cause_z", "baseline_median", "impact_count", "num", "den"]].copy()
        tmp["cause_id"] = cause_id
        all_scores.append(tmp)

    return pd.concat(all_scores, ignore_index=True)


def get_dominant_cause_per_day(
    df_scores: pd.DataFrame,
    df2: pd.DataFrame,
) -> pd.DataFrame:
    """
    Picks the cause with the highest absolute impact for each day,
    then attaches the human-readable cause name and type.
    """
    dominant_by_day = (
        df_scores.assign(abs_imp=df_scores["impact_count"].abs())
                 .sort_values(["date", "abs_imp"], ascending=[True, False])
                 .groupby("date", as_index=False)
                 .first()
                 .drop(columns=["abs_imp"])
    )

    df2_info = df2[["date", "cause_id", "cause", "cause_type", "cause_count"]].copy()
    dominant_by_day = dominant_by_day.merge(df2_info, on=["date", "cause_id"], how="left")

    return dominant_by_day
