# VoLTE Anomaly Detection and Root Cause Analysis

This is a Python pipeline for detecting anomalous days in VoLTE KPI time series and identifying the dominant contributing call-drop cause for each anomaly day.

This project uses **Median Absolute Deviation (MAD)** based anomaly detector with separate weekday and weekend baselines to deal with seasonality, then applies an **impact-based cause scoring** approach to determine which underlying cause most strongly contributed to each detected anomaly.

---

## Overview

In operational telecom KPI data, traffic behavior is often noisy, non-Gaussian, and different on weekdays versus weekends. Because of this, standard mean/std-based methods may be unstable or overly sensitive to outliers.

This pipeline addresses that by:

- using **Modified Z-Score** based on **MAD**
- splitting historical baselines into **weekday** and **weekend** windows
- detecting anomaly days at the KPI level
- scoring each call-drop cause separately using daily ratios
- selecting the **dominant cause** using an impact score

---

## Methodology

### 1. KPI Anomaly Detection
The KPI time series is evaluated day by day using a rolling historical baseline.

For each day:
- if it is a weekday, only previous weekdays are used in the baseline
- if it is a weekend, only previous weekend days are used in the baseline

The anomaly score is computed using the **Modified Z-Score**:

\[
Z = 0.6745 \times \frac{x - \text{median}}{\text{MAD}}
\]

Days with absolute Z-score above the chosen threshold are flagged as anomalies.

### 2. Cause Analysis
For each unique call-drop cause:

- a daily ratio is computed as:

`cause_count / call_answered_count`

- the same anomaly detection logic is applied to that cause ratio
- an impact score is computed as:

`impact_count = (ratio - baseline_median) × call_answered_volume`

For each anomaly day, the cause with the largest absolute impact score is selected as the dominant cause.

---

## Project Structure

```text
├── run.py
├── detector.py
├── cause_analysis.py
├── README.md
└── requirements.txt