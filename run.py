"""
run.py
------
Entry point for the VoLTE anomaly detection pipeline.

Edit the CONFIG section below to point to your input files
and tune detection parameters, then run:

    python run.py
"""

import pandas as pd
from detector import detect_anomalies_mad_weekend_split
from cause_analysis import load_and_clean_cause_data, score_causes, get_dominant_cause_per_day

# =============================================================================
# CONFIG — edit these before running
# =============================================================================

# Path to the KPI file (single-column CSV-in-Excel, date+value per row)
KPI_FILE       = "cqi-volte-drop.xlsx"
KPI_SHEET      = "2025_cqi-volte-drop"

# Path to the VoLTE daily summary (cause breakdown) file
CAUSE_FILE     = "VOLTE_DAILY_summary.xlsx"

# Output file
OUTPUT_FILE    = "anomaly_results_causeadvance.xlsx"

# Detection parameters
WINDOW_WEEK    = 35     # look-back days for weekday baseline
WINDOW_WEEKEND = 42     # look-back days for weekend baseline
THRESHOLD      = 3.5    # modified Z-score threshold
MIN_BASELINE   = 7      # minimum baseline points required

# Cause scoring parameter
MIN_COUNT_GATE = 20     # ignore causes with fewer daily counts than this (set 0 to disable)

# =============================================================================


def load_kpi(filepath: str, sheet_name: str) -> pd.DataFrame:
    """
    Reads the KPI Excel file (column A only, CSV-style: date,value).
    Expects rows like: '01.01.2025,"0.123"'
    """
    raw = pd.read_excel(
        filepath,
        sheet_name=sheet_name,
        usecols=[0],
        header=None,
        names=["raw"],
        dtype=str,
    )

    split = raw["raw"].str.split(",", n=1, expand=True)
    split.columns = ["date_str", "value_str"]
    split = split[split["date_str"].str.lower() != "category"].copy()

    split["value"] = (
        split["value_str"]
        .str.replace('"', '', regex=False)
        .str.strip()
        .astype(float)
    )
    split["date"] = pd.to_datetime(split["date_str"].str.strip(), format="%d.%m.%Y")

    return split[["date", "value"]].sort_values("date").reset_index(drop=True)


def main():
    print("=== VoLTE Anomaly Detection Pipeline ===\n")

    # --- Step 1: Load KPI and detect anomalies ---
    print(f"[1/4] Loading KPI data from: {KPI_FILE}")
    df_kpi = load_kpi(KPI_FILE, KPI_SHEET)

    print(f"[2/4] Running anomaly detection  (threshold={THRESHOLD}, window_week={WINDOW_WEEK}, window_weekend={WINDOW_WEEKEND})")
    results_df, anomalies_df = detect_anomalies_mad_weekend_split(
        df_kpi,
        date_col="date",
        value_col="value",
        window_week=WINDOW_WEEK,
        window_weekend=WINDOW_WEEKEND,
        threshold=THRESHOLD,
        min_baseline=MIN_BASELINE,
    )
    print(f"    → {len(anomalies_df)} anomaly day(s) detected out of {len(results_df)} total days.\n")

    # --- Step 2: Load cause data and score causes ---
    print(f"[3/4] Loading cause data from: {CAUSE_FILE}")
    df1, df2 = load_and_clean_cause_data(CAUSE_FILE)

    print(f"      Scoring {df2['cause_id'].nunique()} unique cause(s)...")
    df_scores = score_causes(
        df1, df2,
        window_week=WINDOW_WEEK,
        window_weekend=WINDOW_WEEKEND,
        threshold=THRESHOLD,
        min_baseline=MIN_BASELINE,
        min_count_gate=MIN_COUNT_GATE,
    )

    dominant_by_day = get_dominant_cause_per_day(df_scores, df2)

    # --- Step 3: Join anomalies with dominant cause ---
    df_anomalies = anomalies_df.rename(columns={"Z score": "kpi_z", "value": "kpi_value"}).copy()
    anomalies_with_dominant = df_anomalies.merge(dominant_by_day, on="date", how="left")

    # --- Step 4: Save output ---
    print(f"[4/4] Saving results to: {OUTPUT_FILE}")
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        anomalies_with_dominant.to_excel(writer, sheet_name="anomaly_results", index=False)

    print(f"\nDone. Results saved to '{OUTPUT_FILE}'")


if __name__ == "__main__":
    main()
