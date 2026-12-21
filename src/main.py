
# DecodeLabs - Artificial Intelligence Project 2
# Step 1: Dataset Loading and Exploration

import pandas as pd
from sklearn.datasets import load_iris

# 1. Load the Iris dataset
iris = load_iris(as_frame=True)

# 2. Convert dataset into a DataFrame
df = iris.frame.copy()

# 3. Display first five records
print("\n========== FIRST FIVE RECORDS ==========")
print(df.head())

# 4. Display dataset dimensions
print("\n========== DATASET SHAPE ==========")
print("Rows and Columns:", df.shape)

# 5. Display feature names
print("\n========== FEATURE NAMES ==========")
print(iris.feature_names)

# 6. Display target classes
print("\n========== TARGET CLASSES ==========")
print(iris.target_names)

# 7. Display dataset information
print("\n========== DATASET INFORMATION ==========")
df.info()

# 8. Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# 9. Check missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 10. Count samples in each species
print("\n========== SPECIES DISTRIBUTION ==========")
print(df["target"].value_counts().sort_index())

# Display actual species names
print("\n========== SPECIES NAME DISTRIBUTION ==========")
print(
    df["target"]
    .map(dict(enumerate(iris.target_names)))
    .value_counts()
)

print("\nDataset exploration completed successfully!")

# ==========================================
# STEP 2: DATA PREPROCESSING AND SCALING
# ==========================================

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Separate input features and target
X = df.drop("target", axis=1)
y = df["target"]

print("\n========== INPUT FEATURES ==========")
print(X.head())

print("\n========== TARGET VALUES ==========")
print(y.head())

# 2. Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== TRAIN-TEST SPLIT ==========")
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# 3. Create StandardScaler object
scaler = StandardScaler()

# 4. Fit scaler on training data
X_train_scaled = scaler.fit_transform(X_train)

# 5. Transform testing data
X_test_scaled = scaler.transform(X_test)

print("\n========== SCALED TRAINING DATA ==========")
print(X_train_scaled[:5])

print("\n========== SCALED TESTING DATA ==========")
print(X_test_scaled[:5])

# 6. Verify scaling
print("\n========== SCALING VERIFICATION ==========")
print("Training mean:", X_train_scaled.mean(axis=0))
print("Training standard deviation:",
      X_train_scaled.std(axis=0))

print("\nStep 2 completed successfully!")

# ==========================================
# STEP 3: K-NEAREST NEIGHBORS CLASSIFICATION
# ==========================================

from sklearn.neighbors import KNeighborsClassifier

# 1. Create the KNN model
model = KNeighborsClassifier(n_neighbors=5)

print("\n========== KNN MODEL ==========")
print("Algorithm: K-Nearest Neighbors")
print("Number of Neighbors (K):", 5)

# 2. Train the model
model.fit(X_train_scaled, y_train)

print("\nModel training completed successfully!")

# 3. Predict flower species using test data
predictions = model.predict(X_test_scaled)

print("\n========== MODEL PREDICTIONS ==========")
print("Predicted values:")
print(predictions)

# 4. Display actual and predicted values
print("\n========== ACTUAL VS PREDICTED ==========")

results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

results["Actual Species"] = results["Actual"].map(
    dict(enumerate(iris.target_names))
)

results["Predicted Species"] = results["Predicted"].map(
    dict(enumerate(iris.target_names))
)

print(results.to_string(index=False))

print("\nStep 3 completed successfully!")

# ==========================================
# STEP 4: MODEL EVALUATION
# ==========================================

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# 1. Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

print("\n========== MODEL ACCURACY ==========")
print("Accuracy:", accuracy * 100, "%")

# 2. Generate confusion matrix
cm = confusion_matrix(y_test, predictions)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

# 3. Generate classification report
print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    y_test,
    predictions,
    target_names=iris.target_names
)

print(report)

# 4. Display individual evaluation metrics
print("\n========== FINAL MODEL PERFORMANCE ==========")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nModel evaluation completed successfully!")

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create results folder if it does not exist
os.makedirs("results", exist_ok=True)

# 1. Confusion Matrix Heatmap
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.title("KNN Confusion Matrix")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.tight_layout()

plt.savefig("results/confusion_matrix.png")
plt.close()


# 2. Actual vs Predicted Comparison
plt.figure(figsize=(10, 5))

plt.plot(
    range(len(y_test)),
    y_test.values,
    marker="o",
    label="Actual"
)

plt.plot(
    range(len(predictions)),
    predictions,
    marker="x",
    label="Predicted"
)

plt.title("Actual vs Predicted Iris Species")
plt.xlabel("Test Sample")
plt.ylabel("Species Class")
plt.yticks([0, 1, 2], iris.target_names)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("results/actual_vs_predicted.png")
plt.close()

print("\nStep 5: Visualizations generated successfully!")
print("Check the results folder for both PNG files.")

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

k_values = [3, 5, 7, 9, 11]

accuracy_results = []

print("\n========== K VALUE COMPARISON ==========")

for k in k_values:

    knn = KNeighborsClassifier(n_neighbors=k)

    knn.fit(X_train_scaled, y_train)

    y_pred = knn.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)

    accuracy_results.append(accuracy)

    print(f"K = {k}, Accuracy = {accuracy * 100:.2f}%")

best_index = accuracy_results.index(max(accuracy_results))

print("\n========== BEST K VALUE ==========")
print("Best K:", k_values[best_index])
print("Best Accuracy:", accuracy_results[best_index] * 100, "%")

from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

# Define K values to test
param_grid = {
    "n_neighbors": [3, 5, 7, 9, 11, 13, 15]
}

# Create KNN model
knn = KNeighborsClassifier()

# Apply 5-fold cross-validation
grid_search = GridSearchCV(
    estimator=knn,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy"
)

# Train and evaluate different K values
grid_search.fit(X_train_scaled, y_train)

# Display results
print("\n========== CROSS VALIDATION RESULTS ==========")

for mean_score, params in zip(
    grid_search.cv_results_["mean_test_score"],
    grid_search.cv_results_["params"]
):
    print(
        f"K = {params['n_neighbors']}, "
        f"Cross Validation Accuracy = {mean_score * 100:.2f}%"
    )

print("\n========== BEST CROSS VALIDATION MODEL ==========")
print("Best K:", grid_search.best_params_["n_neighbors"])
print(
    "Best CV Accuracy:",
    f"{grid_search.best_score_ * 100:.2f}%"
)

# Save the best model
best_model = grid_search.best_estimator_

print("\nCross-validation completed successfully!")

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report

# Create machine learning pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier())
])

# Define hyperparameters
param_grid = {
    "knn__n_neighbors": [3, 5, 7, 9, 11, 13, 15]
}

# Grid Search with 5-fold cross-validation
pipeline_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy"
)

# Train using original, unscaled training data
pipeline_search.fit(X_train, y_train)

# Display results
print("\n========== PIPELINE CROSS VALIDATION ==========")

for score, params in zip(
    pipeline_search.cv_results_["mean_test_score"],
    pipeline_search.cv_results_["params"]
):
    print(
        f"K = {params['knn__n_neighbors']}, "
        f"Accuracy = {score * 100:.2f}%"
    )

print("\n========== BEST PIPELINE MODEL ==========")
print("Best K:", pipeline_search.best_params_["knn__n_neighbors"])
print(
    "Best CV Accuracy:",
    f"{pipeline_search.best_score_ * 100:.2f}%"
)

# Evaluate best pipeline on untouched test data
best_pipeline = pipeline_search.best_estimator_

pipeline_predictions = best_pipeline.predict(X_test)

final_accuracy = accuracy_score(y_test, pipeline_predictions)

print("\n========== FINAL TEST PERFORMANCE ==========")
print(f"Test Accuracy: {final_accuracy * 100:.2f}%")

print("\n========== CLASSIFICATION REPORT ==========")
print(
    classification_report(
        y_test,
        pipeline_predictions,
        target_names=iris.target_names
    )
)

print("\nStep 8: Leakage-safe pipeline completed successfully!")

import joblib
import os

# Create models folder
os.makedirs("models", exist_ok=True)

# Save the best trained pipeline
joblib.dump(
    best_pipeline,
    "models/iris_knn_model.pkl"
)

print("\n========== MODEL SAVING ==========")
print("Model saved successfully!")
print("Location: models/iris_knn_model.pkl")

# STEP 10: LOAD SAVED MODEL AND PREDICT NEW FLOWER

import joblib

# Load the previously saved model
loaded_model = joblib.load("models/iris_knn_model.pkl")

# New flower measurements
new_flower = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=X.columns
)

# Predict the flower species
prediction = loaded_model.predict(new_flower)

# Display the result
predicted_species = iris.target_names[prediction[0]]

print("\n========== NEW FLOWER PREDICTION ==========")
print("Sepal Length: 5.1 cm")
print("Sepal Width: 3.5 cm")
print("Petal Length: 1.4 cm")
print("Petal Width: 0.2 cm")

print("\nPredicted Flower Species:", predicted_species)
print("\nStep 10 completed successfully!")
