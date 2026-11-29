# Wearable Multi-Sensor Activity-State Classification

A Raspberry Pi 5 prototype for classifying four activity states by combining heart-rate and motion signals with a lightweight Kolmogorov–Arnold Network (KAN).

## Overview

The system combines physiological data from a MAX30102 optical pulse sensor with motion data from an MPU6050 accelerometer. A rolling feature extractor creates a 12-value input vector, which is classified locally by a NumPy-based KAN model.

The target states are:

- REST
- STRESS
- AEROBIC
- ANAEROBIC

## Hardware

- Raspberry Pi 5
- MAX30102 optical pulse / heart-rate sensor
- MPU6050 accelerometer and gyroscope module

## Runtime Configuration

| Component | Configuration |
|---|---|
| MAX30102 stream | 100 Hz |
| MPU6050 sampling | Approximately 50 Hz |
| Feature window | 10 seconds |
| Prediction interval | Every 2 seconds |
| Inference | Local, using the stored KAN model |

Each prediction uses a rolling window, so consecutive feature rows overlap.

## Feature Extraction

The model receives 12 features in this exact order.

**Heart-rate features**
1. `HR_mean`
2. `HR_std`
3. `HR_min`
4. `HR_max`

**Accelerometer-derived features**
5. `ACC_mag_mean`
6. `ACC_mag_std`
7. `ACC_mag_max`
8. `ACC_mag_min`
9. `ACC_energy`
10. `ACC_jerk_std`
11. `ACC_jerk_max`
12. `ACC_SMA`

The motion features summarize acceleration magnitude, activity energy, jerk, and signal magnitude area.

## Model

The project uses a Kolmogorov–Arnold Network (KAN) with a NumPy-based inference implementation. The stored model and label information are loaded locally for classification.

## Repository Contents

- `wearable_kan_live.py` — live sensor acquisition and classification
- `kan_numpy_model.py` — NumPy-based KAN implementation
- `train_kan.py` — model training script
- `test_kan_csv.py` — CSV-based model evaluation
- `trained_kan_rpi5.pkl` — saved model bundle
- `wearable_4state.csv` — model dataset

## Evaluation

| Evaluation | Accuracy | Macro F1 |
|---|---:|---:|
| Bundled holdout dataset | 87.75% | 87.72% |
| Generated two-hour feature trace | 95.92% | 95.91% |

The two-hour trace contains 3,600 feature rows divided into four consecutive 30-minute state blocks. Its result describes that generated trace only; it is not a physical two-hour sensor recording or an independent real-world performance estimate.

The holdout result is also a prototype-stage evaluation. Real-world accuracy, participant-to-participant generalization, and performance during activity transitions require further validation using labeled physical sensor recordings.

## Limitations and Future Work

- Collect and label physical sensor recordings for each activity state.
- Evaluate using session-separated or participant-separated test data.
- Improve PPG signal-quality checks and handling of invalid heart-rate estimates.
- Verify that offline and live feature extraction use identical definitions and scaling.
- Measure inference latency, CPU usage, memory use, and power consumption on Raspberry Pi 5.
- Evaluate performance during transitions between activity states.

## Disclaimer

This is an activity-state classification prototype, not a medical device. It is not intended for diagnosis or clinical decision-making.
