# Wearable Activity-State Classification

A wearable activity-state classification prototype using heart-rate and motion data, with local inference on Raspberry Pi 5.

## Overview

The system uses physiological and motion signals to classify four activity states:

- Rest
- Stress
- Aerobic
- Anaerobic

It combines heart-rate features from the MAX30102 sensor with motion features from the MPU6050 accelerometer. A Kolmogorov–Arnold Network (KAN) model performs classification, and a Flask dashboard displays live monitoring information.

## Hardware

- Raspberry Pi 5
- MAX30102 heart-rate / SpO₂ sensor
- MPU6050 accelerometer

## Technologies

- Python
- NumPy
- Flask
- Kolmogorov–Arnold Network (KAN)

## Evaluation

| Evaluation | Accuracy | Macro F1 |
|---|---:|---:|
| Empatica E4 holdout evaluation | 87.75% | 87.72% |
| Two-hour on-device recording | 90.69% | 90.69% |

The on-device recording contained 3,600 samples, of which 3,265 were classified correctly. These are separate evaluations and should not be treated as a direct comparison.

## Project Status

Working prototype with on-device inference and a live monitoring dashboard.

## Notes

This repository is being prepared for publication. Setup instructions and implementation files will be added as the project is organized.
