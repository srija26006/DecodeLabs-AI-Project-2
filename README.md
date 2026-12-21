# Iris Flower Classification Using Machine Learning

## Project Overview

This project implements an Iris Flower Classification system using Machine Learning. It predicts the species of an Iris flower based on four numerical measurements:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

The project uses the K-Nearest Neighbors (KNN) classification algorithm and provides an interactive web application built with Streamlit.

## Objectives

- Explore and understand the Iris dataset.
- Perform data preprocessing and feature scaling.
- Train a KNN classification model.
- Evaluate model performance using classification metrics.
- Optimize the K value using cross-validation.
- Predict the species of new flower measurements.
- Build an interactive prediction application.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit

## Dataset Description

The project uses the Iris dataset available through Scikit-learn.

Dataset characteristics:

- Total samples: 150
- Input features: 4
- Target classes: 3
- Samples per class: 50

### Flower Species

1. Iris Setosa
2. Iris Versicolor
3. Iris Virginica

## Machine Learning Methodology

1. Load and explore the Iris dataset.
2. Separate input features and target labels.
3. Split the dataset into 80% training and 20% testing data.
4. Apply StandardScaler to standardize the features.
5. Train a K-Nearest Neighbors classifier.
6. Evaluate the model using accuracy, confusion matrix, precision, recall and F1-score.
7. Perform 5-fold cross-validation using GridSearchCV.
8. Use a Scikit-learn Pipeline to prevent data leakage during cross-validation.
9. Save the trained pipeline using Joblib.
10. Load the saved model to predict new flower measurements.

## Model Performance

| Metric | Result |
|---|---:|
| Algorithm | KNN |
| Best K value | 5 |
| Test Accuracy | 93.33% |
| Best Cross-validation Accuracy | 96.67% |

## Project Structure

```text
```
## Project Structure

DecodeLabs-AI-Project-2/
|
|-- data/
|-- models/
|   |-- iris_knn_model.pkl
|
|-- results/
|   |-- confusion_matrix.png
|   |-- actual_vs_predicted.png
|
|-- screenshots/
|-- src/
|   |-- main.py
|
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd DecodeLabs-AI-Project-2
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Train and save the model

```bash
python src/main.py
```

### 5. Launch the Streamlit application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## Application Features

- Accepts four flower measurements.
- Uses the saved KNN pipeline for prediction.
- Displays the predicted Iris flower species.
- Provides an interactive Streamlit interface.

## Conclusion

This project demonstrates the implementation of a supervised Machine Learning classification workflow, including data exploration, preprocessing, model training, evaluation, cross-validation, model persistence and interactive prediction.

The trained model can classify Iris flower species using their physical measurements.
