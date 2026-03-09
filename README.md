# Toxic Comment Detection and Deletion using Machine Learning

## Overview

This project implements a **machine learning-based toxic comment detection system** that automatically identifies and filters harmful online comments. The system analyzes textual data and classifies comments into toxic or non-toxic categories using multiple machine learning algorithms.

The goal of this project is to help **create safer online communities** by detecting abusive language, hate speech, and offensive comments automatically.

---

# Features

* Detects toxic comments from user datasets
* Preprocesses text using NLP techniques
* Converts text into numerical features using **TF-IDF**
* Implements multiple machine learning algorithms:

  * Support Vector Machine (SVM)
  * Logistic Regression
  * Naive Bayes
  * Decision Tree
  * Random Forest
  * K-Nearest Neighbors (KNN)
* Compares model accuracy and Hamming Loss
* Displays performance graph
* Predicts toxicity for new comments
* Automatically **removes toxic comments from dataset**

---

# Technologies Used

* Python
* Machine Learning
* Natural Language Processing (NLP)
* Tkinter (GUI)
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* NLTK

---

# Machine Learning Workflow

1. Data Collection
2. Data Preprocessing
3. Feature Extraction using TF-IDF
4. Model Training
5. Toxic Comment Detection
6. Performance Evaluation
7. Toxic Comment Removal

---

# Project Architecture

```
Dataset
   │
   ▼
Data Preprocessing
   │
   ▼
TF-IDF Feature Extraction
   │
   ▼
Machine Learning Models
(SVM, LR, NB, DT, RF, KNN)
   │
   ▼
Toxic Comment Detection
   │
   ▼
Delete Toxic Comments
```

---

# Installation

### 1 Clone the Repository

```bash
git clone https://github.com/yourusername/toxic-comment-detection.git
cd toxic-comment-detection
```

### 2 Install Dependencies

```bash
pip install pandas numpy scikit-learn nltk matplotlib
```

### 3 Download NLTK Resources

```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
```

### 4 Run the Project

```bash
python app.py
```

---

# Dataset

The system uses a **toxic comment dataset** containing labels such as:

* toxic
* severe_toxic
* obscene
* threat
* insult
* identity_hate

Example dataset source:

Kaggle Toxic Comment Classification Dataset.

---

# Results

The system compares multiple machine learning models based on:

* Accuracy
* Hamming Loss

Logistic Regression achieved the **highest accuracy (~89%)** and lowest loss, making it the best-performing model.

---

# Future Improvements

* Implement deep learning models (LSTM / Transformers)
* Deploy as a **web application**
* Integrate with **social media platforms**
* Real-time comment moderation
* Improve accuracy using large datasets

---

# Applications

* Social media comment moderation
* Online community management
* Hate speech detection
* Content filtering systems

---


# Developed For

This project is developed for **academic and educational purposes**.

---
