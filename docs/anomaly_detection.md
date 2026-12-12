
# Anomaly Detection — EcoMeter Intelligence

## 1. Objective

The objective is to identify unusual household energy-consumption
patterns using an unsupervised machine learning approach.

The system uses Isolation Forest to assign anomaly scores to
hourly observations.

An unusual observation is a candidate for further investigation.
It does not automatically indicate equipment failure or energy waste.

## 2. Dataset

- Source: UCI Individual Household Electric Power Consumption
- Granularity: Hourly
- Training observations: 23,653
- Validation observations: 5,069
- Test observations: 5,069

## 3. Features

The detector uses these eight features:

1. Global_active_power
2. hour
3. day_of_week
4. is_weekend
5. month
6. lag_1
7. lag_24
8. rolling_mean_24

## 4. Model

Algorithm: Isolation Forest

Configuration:
- n_estimators: 200
- contamination: auto
- random_state: 42
- n_jobs: -1

The model was fitted using training data only.

## 5. Threshold Calibration

The default Isolation Forest prediction threshold produced
a high unusual-observation rate.

To establish a more controlled threshold, the 5th percentile
of training-set anomaly scores was selected.

Calibrated threshold:

-0.581835

Lower anomaly scores indicate observations that are more unusual.

The threshold was calculated using training data only and
kept fixed for validation and test evaluation.

## 6. Results

| Dataset | Total Rows | Unusual Rows | Unusual Rate |
|---|---:|---:|---:|
| Training | 23,653 | 1,185 | 5.00% |
| Validation | 5,069 | 178 | 3.51% |
| Test | 5,069 | 28 | 0.55% |

## 7. Interpretation

The unusual-observation rate differs across the three time periods.

This may indicate differences in the distribution of energy
consumption patterns over time.

The test unusual rate is lower than the validation rate.
This does not prove that the test period had fewer real-world
faults or energy-wasting events.

## 8. Limitations

- The dataset does not provide verified anomaly labels.
- Detected observations cannot be treated as confirmed faults.
- The 5th-percentile threshold is an initial design choice,
  not a proven optimal threshold.
- Performance must be evaluated further using expert-reviewed
  observations or labelled anomaly data.
- The current detector is based on household consumption data.

## 9. Future Improvements

- Integrate weather and contextual information.
- Investigate seasonal changes in consumption patterns.
- Compare Isolation Forest with alternative anomaly-detection methods.
- Add explainable anomaly alerts.
- Evaluate alerts using labelled or expert-reviewed data.
