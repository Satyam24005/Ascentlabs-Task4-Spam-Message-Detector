# Scam Message Detector - Machine Learning Project

## Project Overview

The Scam Message Detector is a Machine Learning project developed as part of the Ascent Labs Internship. It identifies whether a text message is **Safe** or **Scam** using Natural Language Processing (NLP) and the Multinomial Naive Bayes classification algorithm.

The model analyzes message text, extracts important features using TF-IDF Vectorization, and predicts the message category.

## Objectives

- Detect scam messages using Machine Learning.
- Classify messages into Safe and Scam categories.
- Apply text preprocessing techniques.
- Convert text into numerical features using TF-IDF.
- Train and evaluate a classification model.
- Predict whether newly entered messages are safe or fraudulent.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Natural Language Processing (NLP)

## Dataset Information

**Dataset:** `scam_messages.csv`

The dataset contains 6,065 records with the following columns:

| Column | Description |
|---|---|
| message_id | Unique message identifier |
| text | Message content |
| label | Message category |

**Classification Labels:**
- `safe` – Legitimate messages.
- `scam` – Suspicious or fraudulent messages.

## Project Workflow

1. Load the dataset using Pandas.
2. Select the required columns.
3. Handle missing values and duplicate messages.
4. Convert labels into numerical values.
5. Clean and preprocess message text.
6. Split the dataset into training and testing sets.
7. Apply TF-IDF Vectorization.
8. Train the Multinomial Naive Bayes model.
9. Evaluate model performance.
10. Predict new messages.
11. Save the trained model and vectorizer using Joblib.

## Machine Learning Algorithm

**Multinomial Naive Bayes**

Multinomial Naive Bayes is a supervised Machine Learning algorithm commonly used for text classification tasks. It learns patterns from labelled messages and predicts whether a new message belongs to the Safe or Scam category.

**Feature Extraction:** TF-IDF Vectorization

## Model Evaluation

The model is evaluated using:

- Accuracy Score
- Precision
- Recall
- F1-Score
- Confusion Matrix

A confusion matrix is also generated using Seaborn to visualize the classification results.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Satyam24005/Ascentlabs-Task4-Spam-Message-Detector.git
```

### 2. Navigate to the Project Folder

```bash
cd Ascentlabs-Task4-Spam-Message-Detector
```

### 3. Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

### 4. Run the Python Program

```bash
python Task4.py
```

## Project Structure

```text
Ascentlabs-Task4-Spam-Message-Detector/
│
├── Task4.py
├── scam_messages.csv
├── scam_model.pkl
├── vectorizer.pkl
└── README.md
```

The `.pkl` files are generated after training the model.

## Sample Predictions

| Message | Prediction |
|---|---|
| Hey, how are you doing? | Safe |
| Congratulations! You won a cash prize. Claim now! | Scam |
| Your account will be blocked. Click this link immediately. | Scam |
| I will call you later. | Safe |

*Predictions are illustrative and depend on the trained model.*

## Key Features

- Automated scam message detection.
- Text preprocessing and feature extraction.
- Machine Learning-based classification.
- Interactive message prediction through the terminal.
- Model saving for future use.

## Learning Outcomes

Through this project, I learned about:

- Natural Language Processing.
- Text preprocessing.
- TF-IDF feature extraction.
- Naive Bayes classification.
- Model evaluation and performance analysis.
- Saving and reusing Machine Learning models.

## Author

**Satyam Mishra**
