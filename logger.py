import serial
import pandas as pd

PORT = '/dev/cu.usbmodemDCDA0C225B002'
BAUD_RATE = 115200

ser = serial.Serial(PORT, BAUD_RATE)

data = []

print("Receiving data... Press Ctrl+C to stop.")

try:
    while True:
        line = ser.readline().decode('utf-8').strip()
        print(line)

        if line.startswith("time_ms"):
            continue

        values = line.split(',')

        if len(values) == 10:
            data.append(values)

except KeyboardInterrupt:
    columns = [
        "time_ms", "accel_x", "accel_y", "accel_z",
        "gyro_x", "gyro_y", "gyro_z", "yaw", "roll", "pitch"
    ]
    df = pd.DataFrame(data, columns=columns)

    # We are now keeping the gyroscope data!
    sensor_df = df[["time_ms", "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]]

    # Change filename based on what you are recording!
    sensor_df.to_csv(
        "throw_2.csv",
        mode="a",
        header=False,
        index=False
    )

    print("\nCSV saved successfully!")
    ser.close()