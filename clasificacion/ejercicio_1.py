import pandas as pd
import numpy as np
from scipy.signal import welch
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import matplotlib.pyplot as plt
import seaborn as sns

df1 = pd.read_csv("Patient1.csv")
df2 = pd.read_csv("Patient2.csv")
df3 = pd.read_csv("Patient3.csv")

df = pd.concat([df1, df2, df3], ignore_index=True)

df["Target"] = df["Target"].replace(2, 1)

fs = 1000  
window_size = fs  

signal_cols = df.columns[1:-1]  

def compute_features(signal):
    features = {}

    
    features["rms"] = np.sqrt(np.mean(signal**2))
    features["var"] = np.var(signal)
    features["mav"] = np.mean(np.abs(signal))
    features["zc"] = np.sum(np.diff(np.sign(signal)) != 0)

    
    freqs, psd = welch(signal, fs)
    features["mean_freq"] = np.sum(freqs * psd) / np.sum(psd)
    features["median_freq"] = freqs[np.where(np.cumsum(psd) >= np.sum(psd)/2)[0][0]]
    features["power"] = np.sum(psd)

    return features

data = []

for start in range(0, len(df) - window_size, window_size):
    window = df.iloc[start:start + window_size]

    row_features = {}

    for col in signal_cols:
        feats = compute_features(window[col].values)
        for k, v in feats.items():
            row_features[f"{col}_{k}"] = v

    row_features["Target"] = window["Target"].mode()[0]

    data.append(row_features)

features_df = pd.DataFrame(data)

print("Shape dataset final:", features_df.shape)

X = features_df.drop("Target", axis=1)
y = features_df["Target"]

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

def evaluate_model(model, name):
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)
    y_pred_test = model.predict(X_test)

    print(f"\n=== {name} ===")
    print("Train:", accuracy_score(y_train, y_pred_train))
    print("Val:", accuracy_score(y_val, y_pred_val))
    print("Test:", accuracy_score(y_test, y_pred_test))

    print("\nClassification Report (Test):")
    print(classification_report(y_test, y_pred_test))

knn_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", KNeighborsClassifier())
])

knn_params = {
    "model__n_neighbors": [3,5,7]
}

knn_grid = GridSearchCV(knn_pipeline, knn_params, cv=3)
evaluate_model(knn_grid, "KNN")


dt = DecisionTreeClassifier(max_depth=5)
evaluate_model(dt, "Decision Tree")


rf = RandomForestClassifier(n_estimators=100)
evaluate_model(rf, "Random Forest")


gb = GradientBoostingClassifier()
evaluate_model(gb, "Gradient Boosting")


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

history = model.fit(
    X_train_scaled, y_train,
    validation_data=(X_val_scaled, y_val),
    epochs=20,
    batch_size=32,
    verbose=1
)

loss, acc = model.evaluate(X_test_scaled, y_test)
print("\n=== DNN ===")
print("Test Accuracy:", acc)

from sklearn.metrics import confusion_matrix

rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix - Random Forest")
plt.show()

sample = X_test.iloc[0:1]
prediction = rf.predict(sample)

print("\nPredicción muestra artificial:", prediction)