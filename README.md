#  Fake News Detection using NLP & Machine Learning

This project builds an end-to-end Fake News Detection system that classifies news articles as **Fake** or **Real** using NLP and Machine Learning techniques.  
It includes data preprocessing, model training, evaluation, and a Streamlit web app for real-time predictions.

---

##  Problem Statement

The spread of fake news on online platforms can mislead people and damage trust.  
The goal of this project is to automatically detect whether a given news article is fake or real.

---

##  Dataset

- Public fake vs real news dataset
- Columns: `title`, `text`, `subject`, `date`, `label`
- Labels: `0 = Fake`, `1 = Real`

---

##  Tech Stack

- **Language:** Python  
- **Libraries:** scikit-learn, pandas, numpy, nltk, matplotlib, seaborn  
- **NLP:** text cleaning, stopword removal, lemmatization, TF-IDF  
- **Model:** Linear SVC (Support Vector Machine)  
- **App:** Streamlit  

---

##  Approach

1. Loaded and combined real and fake news datasets.
2. Performed text preprocessing:
   - Lowercasing, removing URLs, special characters, stopwords
   - Lemmatization using NLTK
3. Converted cleaned text to numerical features using **TF-IDF** (unigrams + bigrams).
4. Trained and compared multiple models:
   - Logistic Regression  
   - Multinomial Naive Bayes  
   - Linear SVC  
5. Selected **Linear SVC** as the best performing model.
6. Saved the trained model and TF-IDF vectorizer with `joblib`.
7. Built a **Streamlit** app for real-time predictions.

---

##  Results

- **Linear SVC + TF-IDF**
  - Accuracy: **99.49%**
  - Very balanced precision, recall, and F1-score for both classes
  - Only **46 misclassified samples out of 8,980**

Confusion matrix:

![Confusion Matrix](path/to/your/confusion_matrix.png)

---

##  How to Run Locally

```bash
git clone https://github.com/<your-username>/fake-news-detection.git
cd fake-news-detection

pip install -r requirements.txt

streamlit run app.py
