# 🧠 Sentiment Analysis Studio
live : https://sentiment-analysis-cid53dn2ttmdtjg2hucbpp.streamlit.app/
### Advanced NLP & Machine Learning Application

An interactive, AI-powered Natural Language Processing application for
analyzing customer reviews, feedback, and textual data. It classifies
text into **Positive, Negative, and Neutral** sentiments through an
intuitive Streamlit dashboard.

## 🚀 Overview

Sentiment Analysis Studio transforms unstructured text into useful
insights using NLP and supervised Machine Learning. It combines TF-IDF
feature extraction with multiple classifiers to identify sentiment
patterns, evaluate model performance, and analyze customer feedback.

## ✨ Key Features

-   Real-time sentiment prediction.
-   Positive, Negative, and Neutral classification.
-   Logistic Regression, Multinomial Naive Bayes, and Support Vector
    Machine (SVM).
-   TF-IDF vectorization with unigram and bigram features.
-   Automated text cleaning and normalization.
-   Custom CSV dataset uploading and model training.
-   Accuracy, Precision, Recall, and F1-Score evaluation.
-   Interactive sentiment charts and confusion matrix.
-   Bulk review analysis.
-   CSV export of prediction results.
-   Modern dark-themed Streamlit interface.

## 🛠️ Technology Stack

  Category           Technologies
  ------------------ ---------------------------------------
  Programming        Python
  NLP                Text Preprocessing, TF-IDF
  Machine Learning   Scikit-learn
  Algorithms         Logistic Regression, Naive Bayes, SVM
  Data Processing    Pandas, NumPy
  Visualization      Plotly
  Web Framework      Streamlit
  Model Utilities    Joblib

## 🏗️ Project Architecture

``` text
User Input / CSV Dataset
         |
         v
   Text Preprocessing
         |
         v
   TF-IDF Vectorization
         |
         v
   Machine Learning Model
         |
         v
  Sentiment Classification
         |
    +----+----+
    |    |    |
    v    v    v
 Positive Neutral Negative
         |
         v
 Interactive Dashboard
         |
         v
 Analytics & CSV Export
```

## 📂 Project Structure

``` text
Sentiment-Analysis-Studio/
├── app.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the repository

``` bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the project directory

``` bash
cd Sentiment-Analysis-Studio
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

### 4. Launch the application

``` bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

## 📊 Machine Learning Models

-   **Logistic Regression:** Learns linear decision boundaries for
    sentiment classification.
-   **Multinomial Naive Bayes:** Uses probabilistic classification for
    text features.
-   **Support Vector Machine:** Finds decision boundaries that separate
    sentiment classes.

Models are evaluated on a held-out test dataset using classification
metrics and a confusion matrix.

## 📁 Custom Dataset Format

Upload a CSV file containing two columns named `text` and `sentiment`.

  text                                    sentiment
  --------------------------------------- -----------
  Amazing product and excellent service   positive
  Very poor quality and disappointing     negative
  The product arrived today               neutral

Supported labels: `positive`, `negative`, `neutral`.

## 🎯 Applications

-   Customer feedback and satisfaction analysis
-   E-commerce product review analysis
-   Brand reputation monitoring
-   Social media sentiment analysis
-   Business intelligence and text analytics

## ⚠️ Limitations

-   The baseline system is primarily designed for English text.
-   The built-in dataset is for demonstration and education, not
    benchmark evaluation.
-   Real-world performance depends on dataset quality, size, and
    diversity.
-   Sarcasm, context, and mixed-language text may be misclassified.

## 🔮 Future Enhancements

-   BERT and Transformer-based sentiment classification
-   Multilingual sentiment analysis
-   Urdu and Roman Urdu support
-   Aspect-Based Sentiment Analysis (ABSA)
-   Advanced emotion detection
-   Real-time social media analytics
-   Production-grade deployment

## 👨‍💻 Author

**Rao Subhan**\
AI & Machine Learning Developer \| NLP Enthusiast

-   GitHub: https://github.com/codewithsubhan1-design

------------------------------------------------------------------------

**Built with Python, Natural Language Processing, and Machine
Learning.**

*Turning unstructured text into meaningful sentiment insights.*
