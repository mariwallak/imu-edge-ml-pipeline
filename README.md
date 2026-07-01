# Edge ML: Real-Time Arm Motion Classification Suite

An end-to-end Edge Machine Learning system that streams real-time Inertial Measurement Unit (IMU) telemetry over a serial port, processes dynamic signal transformations through rolling temporal windows, and performs live classification using an ensemble classifier in a responsive, non-blocking Streamlit UI wrapper.

## System Architecture & Signal Pipeline

The system is engineered as a decoupled, multi-stage telemetry pipeline:

1. **Hardware Telemetry Ingestion:** Streams raw 6-axis data (3-axis accelerometer, 3-axis gyroscope) over an optimized hardware serial interface (`pySerial`) at a high baud rate (115200).
2. **Feature Engineering Transformation:** Telemetry frames pass through a $25$-sample rolling window layer where statistical transformations (mean, standard deviation, and maximums) are programmatically mapped to capture transient inertial signatures.
3. **Inference Execution Matrix:** Aligned feature matrices are evaluated across a localized Random Forest Classifier trained with balanced class weights to compensate for telemetry sequence disparities.
4. **Temporal Signal Smoothing:** System uses an explicit historical prediction queue (`collections.deque`) governed by a statistical majority vote framework (`statistics.mode`) to eliminate single-frame inference noise and stabilize the live UI output state.

---

## Repository Structure

```text
├── realtime_predict.py               
├── train.py
├── logger.py           
├── requirements.txt     
├── .gitignore           
└── README.md    
```

## Motion Classifications

The model is structurally optimized across four distinct physical operational states:
* Class 0: NO THROW (Ambient, unclassified arm shifts)
* Class 1: OVERHAND THROW (High-velocity, multi-axis kinetic movements)
* Class 2: UNDERHAND TOSS (Linear, low-friction sweeping motions)
* Class 3: RESTING (Static, zero-velocity alignment benchmarks)