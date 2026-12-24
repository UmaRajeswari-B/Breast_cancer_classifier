
# 1. Import Libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout


# 2. Load Dataset

data = load_breast_cancer()

X = data.data
y = data.target

print("Dataset Loaded Successfully!")

# Convert into DataFrame
df = pd.DataFrame(X, columns=data.feature_names)

df["target"] = y

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nTarget Distribution:")
print(df["target"].value_counts())


# 3. Exploratory Data Analysis (EDA)

sns.countplot(x="target", data=df)
plt.title("Malignant vs Benign Distribution")
plt.xlabel("Target (0 = Malignant, 1 = Benign)")
plt.ylabel("Count")
plt.savefig("class_distribution.png")
plt.show()


# 4. Separate Features and Target

X = df.drop("target", axis=1)
y = df["target"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)


# 5. Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# 6. Feature Scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nFeature Scaling Completed!")


# 7. Build Artificial Neural Network (ANN)

model = Sequential([

    Input(shape=(30,)),

    Dense(16, activation="relu"),

    Dense(8, activation="relu"),

    Dense(1, activation="sigmoid")

])

print("\nANN Model Architecture:")
model.summary()


# 8. Compile Model

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


# 9. Train Model

history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=16,
    validation_split=0.2,
    verbose=1
)


# 10. Evaluate Model

loss, accuracy = model.evaluate(X_test, y_test)

print("\nTest Loss:", loss)
print("Test Accuracy:", accuracy * 100, "%")


# 11. Predictions

y_probability = model.predict(X_test)

y_pred = (y_probability >= 0.5).astype(int).ravel()


# 12. Classification Report

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Malignant", "Benign"]
    )
)


# 13. Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Malignant", "Benign"],
    yticklabels=["Malignant", "Benign"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("confusion_matrix.png")
plt.show()


# 14. Accuracy Graph

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("ANN Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.savefig("accuracy_graph.png")
plt.show()


# 15. Loss Graph

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("ANN Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.savefig("loss_graph.png")
plt.show()


# 16. Save Model

model.save("breast_cancer_model.keras")

print("\nModel Saved Successfully!")


# 17. Test One Sample

sample = X_test[0].reshape(1, 30)

prediction = model.predict(sample)

predicted_class = int(prediction[0][0] >= 0.5)

if predicted_class == 0:
    print("\nPredicted Class: Malignant")
else:
    print("\nPredicted Class: Benign")

print("\nProject Completed Successfully!")
