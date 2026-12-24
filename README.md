# Breast Cancer Classification Using Artificial Neural Network (ANN)

## Project Overview
This project uses an Artificial Neural Network (ANN) to classify breast cancer tumors as **Benign or Malignant** using machine learning and deep learning techniques.

The model is developed using Python and TensorFlow/Keras. It uses the Breast Cancer Wisconsin dataset from Scikit-learn, which contains 569 records and 30 numerical features.

## Objectives
- Analyze and understand the breast cancer dataset.
- Perform data preprocessing and feature scaling.
- Build and train an Artificial Neural Network.
- Evaluate model performance using accuracy, precision, recall, and F1-score.
- Visualize model performance using graphs and a confusion matrix.
- Save the trained model for future predictions.

## Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow
- Keras
- Joblib

## ANN Architecture
The model consists of:
- Input Layer: 30 features
- Hidden Layer 1: 16 neurons (ReLU)
- Hidden Layer 2: 8 neurons (ReLU)
- Output Layer: 1 neuron (Sigmoid)

## Model Performance
- Test Accuracy: **94.74%**
- Test Samples: 114
- Classification: Benign and Malignant

## Project Structure
- `dataset/` – Dataset-related files
- `notebooks/` – Data analysis notebook
- `outputs/` – Graphs and evaluation results
- `model/` – Saved ANN model and scaler
- `src/` – Separate Python modules for data loading, preprocessing, training, evaluation, and prediction
- `main.py` – Main execution file

## How to Run

1. Clone this repository:
   `git clone <your-repository-url>`

2. Navigate to the project folder:
   `cd Breast_Cancer_Classification`

3. Install dependencies:
   `pip install -r requirements.txt`

4. Run the project:
   `python main.py`

## Learning Outcomes
- Understanding Artificial Neural Networks.
- Practical experience with TensorFlow and Keras.
- Data preprocessing and feature scaling.
- Model training and evaluation.
- Building a modular machine learning project.

## Disclaimer
This project is developed for educational purposes only. It is not intended for real-world medical diagnosis or clinical decision-making.
