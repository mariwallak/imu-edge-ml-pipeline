import streamlit as st
import serial
import numpy as np
import joblib
from collections import deque
from statistics import mode, StatisticsError

PORT = "/dev/cu.usbmodemDCDA0C225B002"
BAUD_RATE = 115200

WINDOW_SIZE = 25
SMOOTHING_WINDOW = 5  # Slightly increased for better filtering

st.set_page_config(
    page_title="Arm Motion Tracker",
    page_icon="🦾",
    layout="centered"
)


@st.cache_resource
def load_model():
    # Loads the dictionary containing both the model and the exact feature training order
    data = joblib.load("arm_classifier.pkl")
    return data["model"], data["features"]


model, feature_order = load_model()

st.title("🦾 Live Arm Motion Detection")
st.markdown("---")

# Using a toggle control structure prevents thread locks and manages state safely
tracking_active = st.toggle("Activate Live Tracking", value=False)

prediction_box = st.empty()
debug_box = st.empty()

if tracking_active:
    buffer = deque(maxlen=WINDOW_SIZE)
    prediction_buffer = deque(maxlen=SMOOTHING_WINDOW)

    # Safely initialize the serial connection inside the context loop
    try:
        ser = serial.Serial(PORT, BAUD_RATE, timeout=1)
        ser.reset_input_buffer()
        st.success("Serial stream connected successfully!")
    except Exception as e:
        st.error(f"Failed to connect to serial port {PORT}: {e}")
        tracking_active = False

    # Main application tracking execution block
    while tracking_active:
        try:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if not line or line.startswith("time_ms"):
                continue

            values = line.split(",")
            if len(values) < 7:
                continue

            # Parse strings with data safety guarantees against telemetry glitches
            try:
                sample = [float(v) for v in values[1:7]]
            except ValueError:
                continue  # Skip corrupted frames safely

            buffer.append(sample)

            if len(buffer) < WINDOW_SIZE:
                prediction_box.info(f"Calibrating signal windows... ({len(buffer)}/{WINDOW_SIZE})")
                continue

            # Feature Engineering Transformation Layer
            window = np.array(buffer)
            means = np.mean(window, axis=0)
            stds = np.std(window, axis=0, ddof=1)
            maxs = np.max(window, axis=0)

            # Map array values directly to key-value maps to ensure strict alignment with model expectancies
            raw_keys = ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]
            feature_map = {}
            for idx, key in enumerate(raw_keys):
                feature_map[f"{key}_mean"] = means[idx]
                feature_map[f"{key}_std"] = stds[idx]
                feature_map[f"{key}_max"] = maxs[idx]

            # Construct the exact final feature vector structurally guaranteed to match training order
            features = [feature_map[name] for name in feature_order]
            X = np.array(features).reshape(1, -1)

            # Running Inference Block
            raw_pred = model.predict(X)[0]
            probs = model.predict_proba(X)[0]

            prediction_buffer.append(raw_pred)

            # Robust smoothing vote calculation
            try:
                smoothed_pred = mode(prediction_buffer)
            except StatisticsError:
                smoothed_pred = raw_pred  # Fallback to current state if a true mode tie occurs

            labels = {0: "NO THROW", 1: "OVERHAND THROW", 2: "UNDERHAND TOSS", 3: "RESTING"}
            colors = {0: "#808080", 1: "#FF4B4B", 2: "#00D4B2", 3: "#FFA500"}

            prediction_box.markdown(
                f"""
                <div style="padding:30px; border-left:12px solid {colors[smoothed_pred]}; background:#262730; border-radius:10px;">
                    <h1 style="text-align:center; color:{colors[smoothed_pred]}; margin:0;">
                        {labels[smoothed_pred]}
                    </h1>
                </div>
                """,
                unsafe_allow_html=True
            )

            debug_box.write({
                "Live Prediction": labels[smoothed_pred],
                "Classification Probabilities": {
                    "no_throw": round(probs[0], 3),
                    "overhand": round(probs[1], 3),
                    "underhand": round(probs[2], 3),
                    "resting": round(probs[3], 3)
                }
            })

        except Exception as e:
            st.error(f"Streaming Exception triggered: {e}")
            break

    # Clean up port ownership states when the application loop finishes or toggles off
    if 'ser' in locals() and ser.is_open:
        ser.close()
        st.info("Serial pipeline stream safely closed.")
else:
    prediction_box.warning("Tracking Offline. Flip the toggle switch above to begin streaming hardware datasets.")