# Wearable Multi-Sensor Activity-State Classification Using KAN on Raspberry Pi 5

A Raspberry Pi 5 prototype that combines heart-rate and motion signals to classify four activity states using a lightweight Kolmogorov–Arnold Network (KAN).

## Overview

The system combines infrared photoplethysmography (PPG) from a MAX30102 optical pulse sensor with three-axis acceleration data from an MPU6050. It estimates heart rate, extracts a fixed 12-feature vector from a rolling window, and performs local classification using a NumPy-based KAN implementation.

The four target states are:

- REST
- STRESS
- AEROBIC
- ANAEROBIC

These are experimental activity-state labels for the prototype, not medical diagnoses.

## Hardware

- Raspberry Pi 5
- MAX30102 optical pulse / heart-rate sensor
- MPU6050 accelerometer
- I²C interface

## Runtime Configuration

| Component | Configuration |
|---|---|
| MAX30102 stream | Configured at 100 Hz |
| MPU6050 sampling | Approximately 50 Hz |
| Feature window | 10 seconds |
| Prediction interval | Every 2 seconds |
| Inference | Local, using the stored KAN model |

The two-second prediction interval uses overlapping ten-second windows, so adjacent feature rows are correlated.

## Feature Extraction

The classifier receives 12 features in a fixed order.

**Heart-rate features**
1. `HR_mean`
2. `HR_std`
3. `HR_min`
4. `HR_max`

**Acceleration-magnitude features**
5. `ACC_mag_mean`
6. `ACC_mag_std`
7. `ACC_mag_max`
8. `ACC_mag_min`

**Motion-dynamics features**
9. `ACC_energy`
10. `ACC_jerk_std`
11. `ACC_jerk_max`
12. `ACC_SMA`

The features summarize heart-rate range and variability, acceleration magnitude, motion intensity, jerk, and signal magnitude area. Training and runtime feature order, units, scaling, and windowing must match.

## Model

The project uses a Kolmogorov–Arnold Network (KAN) with a NumPy-based inference implementation. The stored model bundle includes the classifier and label information used to map predictions to the four activity-state labels.

Inference runs locally on Raspberry Pi 5 and does not require a remote model service.

## Evaluation

### Bundled Dataset Holdout

| Metric | Result |
|---|---:|
| Evaluation split | Stratified 20% holdout |
| Random state | 42 |
| Accuracy | 87.75% |
| Macro F1-score | 87.72% |

### Generated Two-Hour Feature Trace

| Metric | Result |
|---|---:|
| Feature rows evaluated | 3,600 |
| Correct predictions | 3,453 |
| Incorrect predictions | 147 |
| Accuracy | 95.92% |
| Macro precision | 95.92% |
| Macro recall | 95.92% |
| Macro F1-score | 95.91% |

The two-hour trace contains four consecutive 30-minute state blocks, with 900 rows per state. Its metrics describe the model’s results on that generated feature trace; it is **not** a physical two-hour sensor recording or an independent real-world performance estimate.

### Per-State Metrics on the Generated Trace

| State | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| REST | 98.54% | 97.78% | 98.16% | 900 |
| STRESS | 96.51% | 98.33% | 97.41% | 900 |
| AEROBIC | 93.38% | 94.00% | 93.69% | 900 |
| ANAEROBIC | 95.25% | 93.56% | 94.39% | 900 |

### Confusion Matrix

Rows are actual labels and columns are predicted labels. Label order: REST, STRESS, AEROBIC, ANAEROBIC.

| Actual \ Predicted | REST | STRESS | AEROBIC | ANAEROBIC |
|---|---:|---:|---:|---:|
| REST | 880 | 20 | 0 | 0 |
| STRESS | 13 | 885 | 2 | 0 |
| AEROBIC | 0 | 12 | 846 | 42 |
| ANAEROBIC | 0 | 0 | 58 | 842 |

The largest confusion pair in this trace is between AEROBIC and ANAEROBIC. These observations apply to this generated trace and do not establish the same error pattern on physical sensor readings.

## Exploratory Model Comparison

| Model / run | Accuracy | Macro F1-score | Evaluation notes |
|---|---:|---:|---|
| KAN — bundled dataset holdout | 87.75% | 87.72% | Stratified 20% holdout |
| Random Forest — earlier prototype | 87.58% | 87.32% | Split parity with the KAN run is not confirmed |
| KAN — generated two-hour trace | 95.92% | 95.91% | Separate generated trace; not a real-sensor test |
| Bonsai / other exploratory runs | No verified score | No verified score | No reproducible four-class result available |

These results are not a strict head-to-head benchmark because the runs were not confirmed to use the same split and preprocessing.

## Repository Contents

- `wearable_kan_live.py` — live sensor acquisition and classification
- `kan_numpy_model.py` — NumPy-based KAN implementation
- `train_kan.py` — model training script
- `test_kan_csv.py` — CSV-based evaluation script
- `trained_kan_rpi5.pkl` — saved model bundle
- `wearable_4state.csv` — dataset used by the model

## Limitations and Future Work

- Collect and label physical sensor recordings for each activity state.
- Evaluate with session-separated or participant-separated test data.
- Improve PPG signal-quality checks and handling of invalid heart-rate estimates.
- Verify that offline and live feature extraction use matching definitions and scaling.
- Measure inference latency, CPU load, memory use, and power consumption on Raspberry Pi 5.
- Evaluate activity transitions and reduce confusion between AEROBIC and ANAEROBIC.

## Disclaimer

This is an activity-state classification prototype, not a medical device. It is not intended for diagnosis or clinical decision-making.
