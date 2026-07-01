import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

WINDOW_SIZE = 25
RAW_FEATURES = ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]

def create_features(df, label):
    df = df.copy()
    for col in RAW_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in RAW_FEATURES:
        df[f"{col}_mean"] = df[col].rolling(WINDOW_SIZE).mean()
        df[f"{col}_std"] = df[col].rolling(WINDOW_SIZE).std()
        df[f"{col}_max"] = df[col].rolling(WINDOW_SIZE).max()

    df = df.dropna()
    df["label"] = label
    return df

FEATURES = []
for col in RAW_FEATURES:
    FEATURES.extend([f"{col}_mean", f"{col}_std", f"{col}_max"])

no_throw = create_features(pd.read_csv("data/no_throw.csv"), 0)
overhand = create_features(pd.read_csv("data/overhand_throw.csv"), 1)
underhand = create_features(pd.read_csv("data/underhand_throw.csv"), 2)
resting = create_features(pd.read_csv("data/resting.csv"), 3)

df = pd.concat([no_throw, overhand, underhand, resting], ignore_index=True)
X = df[FEATURES]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Fit the classifier
model = RandomForestClassifier(n_estimators=50, random_state=42, class_weight="balanced")
model.fit(X_train, y_train)

# --- EVALUATION BLOCK ---
predictions = model.predict(X_test)

print("\n================ MODEL PERFORMANCE STATS ================")
print(f"Overall Accuracy Score: {accuracy_score(y_test, predictions):.4f}")
print("=========================================================")

print("\nClassification Report (Per-Class Performance):")
# Maps integers back to human-readable names for cleaner report printing
target_names = ["NO THROW", "OVERHAND THROW", "UNDERHAND TOSS", "RESTING"]
print(classification_report(y_test, predictions, target_names=target_names))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))
print("=========================================================\n")

# Save the unified pipeline pkl file
joblib.dump({"model": model, "features": FEATURES}, "arm_classifier.pkl")
