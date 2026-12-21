# Scam Message Detector 📩

## Project Overview

The **Scam Message Detector** is a Machine Learning project developed as part of the **Ascent Labs Internship – Task 4**.

The project aims to identify suspicious SMS messages and classify them into two categories:

- **Scam:** Messages that may contain fraudulent or suspicious content.
- **Legitimate:** Normal and genuine messages.

The system uses Natural Language Processing (NLP) techniques and Machine Learning to analyse text messages and predict their categories.

## Objectives

- Load and analyse an SMS dataset.
- Perform text preprocessing and data cleaning.
- Convert text messages into numerical features using TF-IDF.
- Train a Machine Learning classification model.
- Evaluate model performance.
- Predict whether newly entered messages are scam or legitimate.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Natural Language Processing (NLP)

## Machine Learning Algorithm

**Multinomial Naive Bayes**

The project uses Multinomial Naive Bayes for text classification because it works well with word-based numerical features.

### TF-IDF Vectorization

TF-IDF (Term Frequency–Inverse Document Frequency) converts text messages into numerical representations that the Machine Learning model can process.

## Dataset

**SMS Spam Collection Dataset**

The dataset contains SMS messages labelled as:

- `ham` – Legitimate messages
- `spam` – Spam messages

Dataset source: [Kaggle – SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)

## Project Structure

```text
Scam-Message-Detector/
│
├── spam.csv
├── Task4.py
├── scam_model.pkl
├── vectorizer.pkl
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project directory

```bash
cd Scam-Message-Detector
```

### 3. Install required libraries

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

### 4. Download the dataset

Download the SMS Spam Collection dataset from Kaggle and place `spam.csv` in the project folder.

### 5. Run the project

```bash
python Task4.py
```

## Model Workflow

1. Dataset Loading
2. Data Cleaning
3. Text Preprocessing
4. TF-IDF Feature Extraction
5. Train-Test Split (80:20)
6. Multinomial Naive Bayes Model Training
7. Model Evaluation
8. Confusion Matrix Visualization
9. Custom SMS Message Prediction
10. Model Saving using Joblib

## Evaluation Metrics

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

Actual performance metrics are displayed when the program runs.

## Sample Prediction

**Input:**

```text
Congratulations! You have won a lottery.
Click the link to claim your prize.
```

**Expected Output:**

```text
Prediction: SCAM MESSAGE
```

**Another Example:**

```text
Hello, your appointment is confirmed for tomorrow.
```

**Expected Output:**

```text
Prediction: LEGITIMATE MESSAGE
```

*Note: These are illustrative examples. Actual predictions depend on the trained model.*

## Key Features

- Automated SMS message classification.
- Text preprocessing and feature extraction.
- Machine Learning-based prediction.
- Model performance evaluation.
- Interactive command-line message testing.
- Saved model and vectorizer for reuse.

## Skills Gained

- Python Programming
- Data Cleaning and Preprocessing
- Natural Language Processing
- TF-IDF Vectorization
- Machine Learning Classification
- Model Evaluation
- Text Classification

## Future Improvements

- Develop an interactive web application using Flask.
- Add an attractive user interface.
- Support email message detection.
- Improve classification performance.
- Add message history and prediction visualization.

## Disclaimer

This project is developed for educational purposes. Predictions are based on patterns learned from the training dataset and do not guarantee that a message is safe or fraudulent.

## Author

**Satyam Mishra**
