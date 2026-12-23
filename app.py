import os
import re
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ---------------------------------------------------------
# PAGE CONFIG + THEME
# ---------------------------------------------------------
st.set_page_config(
    page_title="Sentiment Analysis Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp {
    background:
      radial-gradient(circle at 10% 0%, rgba(85,75,190,.18), transparent 28%),
      radial-gradient(circle at 95% 8%, rgba(0,190,190,.10), transparent 25%),
      #090d18;
    color: #edf1ff;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #11182a, #0b1020);
    border-right: 1px solid rgba(255,255,255,.08);
}
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px; }
.hero {
    padding: 28px 30px; border-radius: 22px; margin-bottom: 22px;
    background: linear-gradient(115deg, rgba(91,75,210,.27), rgba(20,160,180,.12));
    border: 1px solid rgba(165,170,255,.22);
    box-shadow: 0 18px 55px rgba(0,0,0,.18);
}
.hero h1 { font-size: 2.25rem; font-weight: 800; margin: 0; color: #f5f6ff; }
.hero p { color: #b9c3df; margin: 8px 0 0 0; font-size: 1rem; }
.section-title { font-size: 1.25rem; font-weight: 750; margin: 12px 0 14px; color: #eef1ff; }
.metric-card {
    padding: 18px 20px; border-radius: 16px;
    background: rgba(21,29,49,.82); border: 1px solid rgba(160,170,220,.13);
}
.metric-label { color: #9ba8c7; font-size: .82rem; font-weight: 600; }
.metric-value { color: #f4f6ff; font-size: 1.8rem; font-weight: 800; margin-top: 5px; }
.metric-note { color: #7f8eaf; font-size: .75rem; margin-top: 3px; }
div[data-testid="stForm"], div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: rgba(160,170,220,.15) !important;
}
.stButton button, .stDownloadButton button {
    border-radius: 10px; font-weight: 650; border: 1px solid rgba(140,130,255,.35);
}
.stButton button[kind="primary"] {
    background: linear-gradient(100deg,#6555db,#278cae); color: white; border: none;
}
div[data-testid="stTextArea"] textarea, div[data-testid="stTextInput"] input {
    background: #111a2d; color: #f3f5ff; border: 1px solid #2a3654;
}
div[data-testid="stDataFrame"] { border: 1px solid rgba(160,170,220,.13); border-radius: 12px; }
.small-muted { color: #8e9aba; font-size: .82rem; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# SAMPLE DATASET
# ---------------------------------------------------------
SAMPLE_DATA = [
    ("Absolutely love this product, it works perfectly", "positive"),
    ("Excellent quality and fast delivery", "positive"),
    ("The customer support was very helpful", "positive"),
    ("Amazing experience, I would buy again", "positive"),
    ("This is the best purchase I have made", "positive"),
    ("Very happy with the service", "positive"),
    ("Fantastic quality for the price", "positive"),
    ("Everything was smooth and easy", "positive"),
    ("The app is simple, useful and beautiful", "positive"),
    ("Highly recommended, totally worth it", "positive"),
    ("I am impressed with the results", "positive"),
    ("Delivery was quick and packaging was great", "positive"),
    ("The product exceeded my expectations", "positive"),
    ("Great value and excellent performance", "positive"),
    ("I really enjoyed using this service", "positive"),
    ("Friendly staff and wonderful experience", "positive"),
    ("Works exactly as described, very satisfied", "positive"),
    ("Brilliant product with premium quality", "positive"),
    ("The update made everything much better", "positive"),
    ("Reliable, fast and easy to use", "positive"),

    ("Very disappointed, this product is terrible", "negative"),
    ("Worst experience, complete waste of money", "negative"),
    ("The quality is extremely poor", "negative"),
    ("Customer service was rude and unhelpful", "negative"),
    ("I hate this app, it keeps crashing", "negative"),
    ("The delivery was late and the item was damaged", "negative"),
    ("Not worth the price at all", "negative"),
    ("I will never purchase this again", "negative"),
    ("Very frustrating and difficult to use", "negative"),
    ("The product stopped working after one day", "negative"),
    ("Poor performance and bad support", "negative"),
    ("I regret buying this product", "negative"),
    ("The experience was horrible", "negative"),
    ("Nothing works as promised", "negative"),
    ("The packaging was broken and messy", "negative"),
    ("Slow service and terrible communication", "negative"),
    ("This is a complete failure", "negative"),
    ("The app is full of bugs", "negative"),
    ("I received the wrong item", "negative"),
    ("Extremely unhappy with this purchase", "negative"),

    ("The product arrived this morning", "neutral"),
    ("It is an average product", "neutral"),
    ("The package contains three items", "neutral"),
    ("I have used this for two days", "neutral"),
    ("The product is available in blue", "neutral"),
    ("It works as expected", "neutral"),
    ("The store is located near my house", "neutral"),
    ("I ordered it last week", "neutral"),
    ("The screen size is six inches", "neutral"),
    ("There are several options available", "neutral"),
    ("The service starts at nine am", "neutral"),
    ("The product has a standard design", "neutral"),
    ("I received an email confirmation", "neutral"),
    ("The device comes with a charger", "neutral"),
    ("This is the latest version", "neutral"),
    ("The item is currently in stock", "neutral"),
    ("The meeting is scheduled for Monday", "neutral"),
    ("It has a black cover", "neutral"),
    ("The order number is shown on the receipt", "neutral"),
    ("The website has five main sections", "neutral"),
]

# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------
def clean_text(text):
    """Basic English text normalization; keeps negation words."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def make_model(model_name):
    if model_name == "Logistic Regression":
        return LogisticRegression(max_iter=1500, class_weight="balanced")
    if model_name == "Naive Bayes":
        return MultinomialNB()
    return LinearSVC(class_weight="balanced")

def metric_card(label, value, note=""):
    st.markdown(
        f"""<div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
        </div>""",
        unsafe_allow_html=True
    )

def get_sample_df():
    return pd.DataFrame(SAMPLE_DATA, columns=["text", "sentiment"])

def validate_dataset(df):
    required = {"text", "sentiment"}
    if not required.issubset(set(df.columns)):
        return False, "CSV mein 'text' aur 'sentiment' columns lazmi hain."
    df = df[["text", "sentiment"]].copy()
    df["text"] = df["text"].fillna("").astype(str)
    df["sentiment"] = df["sentiment"].fillna("").astype(str).str.lower().str.strip()
    df = df[df["text"].str.strip() != ""]
    df = df[df["sentiment"].isin(["positive", "negative", "neutral"])]
    if len(df) < 12:
        return False, "Training ke liye kam az kam 12 valid rows honi chahiye."
    if df["sentiment"].nunique() < 2:
        return False, "Dataset mein kam az kam 2 sentiment classes honi chahiye."
    if df["sentiment"].value_counts().min() < 2:
        return False, "Har sentiment class mein kam az kam 2 examples honi chahiye."
    return True, df

# ---------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------
if "trained" not in st.session_state:
    st.session_state.trained = False
if "model" not in st.session_state:
    st.session_state.model = None
if "vectorizer" not in st.session_state:
    st.session_state.vectorizer = None
if "metrics" not in st.session_state:
    st.session_state.metrics = None
if "report_df" not in st.session_state:
    st.session_state.report_df = None
if "cm" not in st.session_state:
    st.session_state.cm = None
if "test_labels" not in st.session_state:
    st.session_state.test_labels = None
if "predictions" not in st.session_state:
    st.session_state.predictions = None
if "model_name" not in st.session_state:
    st.session_state.model_name = None

# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
st.sidebar.markdown("## 🧠 Sentiment Studio")
st.sidebar.markdown("<div class='small-muted'>NLP • Machine Learning • Text Analytics</div>", unsafe_allow_html=True)
page = st.sidebar.radio(
    "NAVIGATION",
    ["Overview", "Train Model", "Live Prediction", "Bulk Analysis", "About Project"]
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Supported labels**")
st.sidebar.markdown("🟢 Positive  \n🔴 Negative  \n⚪ Neutral")
st.sidebar.markdown("---")
st.sidebar.caption("Built with Python, Scikit-learn & Streamlit")

# ---------------------------------------------------------
# HERO
# ---------------------------------------------------------
st.markdown("""
<div class="hero">
  <h1>Sentiment Analysis Studio</h1>
  <p>Understand opinions, classify emotions and turn customer feedback into actionable insights.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# OVERVIEW
# ---------------------------------------------------------
if page == "Overview":
    st.markdown('<div class="section-title">Workspace overview</div>', unsafe_allow_html=True)
    trained = st.session_state.trained
    if trained:
        m = st.session_state.metrics
        c1, c2, c3, c4 = st.columns(4)
        with c1: metric_card("MODEL ACCURACY", f"{m['accuracy']:.1%}", "Held-out test set")
        with c2: metric_card("PRECISION", f"{m['precision']:.1%}", "Weighted average")
        with c3: metric_card("RECALL", f"{m['recall']:.1%}", "Weighted average")
        with c4: metric_card("F1 SCORE", f"{m['f1']:.1%}", "Weighted average")
        st.success(f"Model ready: {st.session_state.model_name}")
        labels = ["negative", "neutral", "positive"]
        cm = st.session_state.cm
        fig = px.imshow(
            cm, text_auto=True, x=labels, y=labels,
            color_continuous_scale="Teal",
            labels=dict(x="Predicted", y="Actual", color="Count"),
            title="Confusion Matrix"
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    else:
        a, b, c = st.columns(3)
        with a: metric_card("SENTIMENT CLASSES", "03", "Positive • Negative • Neutral")
        with b: metric_card("ML ALGORITHMS", "03", "Logistic Regression • NB • SVM")
        with c: metric_card("TEXT FEATURES", "TF-IDF", "Unigrams and bigrams")
        st.info("Start by opening **Train Model** from the sidebar. Train a model before using Live Prediction or Bulk Analysis.")
        sample = get_sample_df()
        counts = sample["sentiment"].value_counts().rename_axis("Sentiment").reset_index(name="Reviews")
        fig = px.pie(counts, names="Sentiment", values="Reviews", hole=.58,
                     title="Sample dataset distribution",
                     color="Sentiment",
                     color_discrete_map={"positive":"#25c58a","negative":"#f05b72","neutral":"#8794ad"})
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------
# TRAIN MODEL
# ---------------------------------------------------------
elif page == "Train Model":
    st.markdown('<div class="section-title">Train your sentiment classifier</div>', unsafe_allow_html=True)
    st.write("Use the built-in sample data or upload your own labeled CSV dataset.")
    source = st.radio("Dataset source", ["Built-in sample dataset", "Upload CSV dataset"], horizontal=True)
    if source == "Built-in sample dataset":
        data = get_sample_df()
        st.caption(f"Loaded {len(data)} sample reviews.")
    else:
        uploaded = st.file_uploader("Upload CSV file", type=["csv"])
        data = None
        if uploaded is not None:
            try:
                raw = pd.read_csv(uploaded)
                valid, result = validate_dataset(raw)
                if valid:
                    data = result
                    st.success(f"Loaded {len(data)} valid rows.")
                else:
                    st.error(result)
            except Exception as e:
                st.error(f"CSV read error: {e}")

    if data is not None:
        st.dataframe(data.head(12), use_container_width=True, hide_index=True)
        st.markdown("**Dataset distribution**")
        counts = data["sentiment"].value_counts().rename_axis("Sentiment").reset_index(name="Reviews")
        fig = px.bar(counts, x="Sentiment", y="Reviews", color="Sentiment",
                     color_discrete_map={"positive":"#25c58a","negative":"#f05b72","neutral":"#8794ad"})
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            model_name = st.selectbox("Machine learning algorithm",
                ["Logistic Regression", "Naive Bayes", "Support Vector Machine"])
        with col2:
            test_size = st.slider("Test data percentage", 15, 40, 25, 5)
        with col3:
            max_features = st.select_slider("TF-IDF max features",
                options=[1000, 2000, 3000, 5000, 8000], value=3000)

        if st.button("🚀 Train Sentiment Model", type="primary", use_container_width=True):
            with st.spinner("Cleaning text, extracting TF-IDF features and training model..."):
                work = data.copy()
                work["cleaned_text"] = work["text"].apply(clean_text)
                work = work[work["cleaned_text"].str.len() > 0]
                try:
                    X_train_text, X_test_text, y_train, y_test = train_test_split(
                        work["cleaned_text"], work["sentiment"],
                        test_size=test_size / 100,
                        random_state=42,
                        stratify=work["sentiment"]
                    )
                    vectorizer = TfidfVectorizer(
                        max_features=max_features,
                        ngram_range=(1, 2),
                        sublinear_tf=True
                    )
                    X_train = vectorizer.fit_transform(X_train_text)
                    X_test = vectorizer.transform(X_test_text)
                    model = make_model(model_name)
                    model.fit(X_train, y_train)
                    preds = model.predict(X_test)

                    metrics = {
                        "accuracy": accuracy_score(y_test, preds),
                        "precision": precision_score(y_test, preds, average="weighted", zero_division=0),
                        "recall": recall_score(y_test, preds, average="weighted", zero_division=0),
                        "f1": f1_score(y_test, preds, average="weighted", zero_division=0)
                    }
                    labels = ["negative", "neutral", "positive"]
                    cm = confusion_matrix(y_test, preds, labels=labels)
                    report = classification_report(y_test, preds, labels=labels,
                                                   output_dict=True, zero_division=0)
                    report_df = pd.DataFrame(report).transpose()

                    st.session_state.model = model
                    st.session_state.vectorizer = vectorizer
                    st.session_state.metrics = metrics
                    st.session_state.report_df = report_df
                    st.session_state.cm = cm
                    st.session_state.test_labels = list(y_test)
                    st.session_state.predictions = list(preds)
                    st.session_state.model_name = model_name
                    st.session_state.trained = True
                    st.success("Training completed successfully. Open Overview or Live Prediction.")
                except ValueError as e:
                    st.error(f"Training error: {e}. Ensure every class has enough examples for the selected test split.")

    if st.session_state.trained:
        st.markdown("---")
        st.markdown("**Latest model evaluation**")
        st.dataframe(st.session_state.report_df.round(3), use_container_width=True)
        st.download_button(
            "⬇ Download classification report",
            st.session_state.report_df.to_csv().encode("utf-8"),
            file_name="classification_report.csv",
            mime="text/csv"
        )

# ---------------------------------------------------------
# LIVE PREDICTION
# ---------------------------------------------------------
elif page == "Live Prediction":
    st.markdown('<div class="section-title">Live sentiment prediction</div>', unsafe_allow_html=True)
    if not st.session_state.trained:
        st.warning("Please train a model first from the Train Model page.")
    else:
        st.caption(f"Active model: {st.session_state.model_name}")
        user_text = st.text_area("Enter a customer review or sentence",
            placeholder="Example: The product quality is excellent and delivery was very fast...",
            height=150)
        if st.button("Analyze Sentiment", type="primary"):
            if not user_text.strip():
                st.warning("Please enter some text.")
            else:
                cleaned = clean_text(user_text)
                if not cleaned:
                    st.warning("No usable English text found after cleaning.")
                else:
                    features = st.session_state.vectorizer.transform([cleaned])
                    prediction = st.session_state.model.predict(features)[0]
                    colors = {"positive":"#25c58a", "negative":"#f05b72", "neutral":"#91a0ba"}
                    icons = {"positive":"😊", "negative":"☹️", "neutral":"😐"}
                    st.markdown(
                        f"""<div class="metric-card" style="text-align:center;padding:28px;">
                        <div class="metric-label">PREDICTED SENTIMENT</div>
                        <div style="font-size:2.2rem;font-weight:800;color:{colors[prediction]};margin-top:8px;">
                        {icons[prediction]} {prediction.upper()}</div>
                        <div class="metric-note">Prediction generated by your trained machine learning model</div>
                        </div>""", unsafe_allow_html=True
                    )
                    st.write("**Processed text:**", cleaned)

# ---------------------------------------------------------
# BULK ANALYSIS
# ---------------------------------------------------------
elif page == "Bulk Analysis":
    st.markdown('<div class="section-title">Bulk review analysis</div>', unsafe_allow_html=True)
    if not st.session_state.trained:
        st.warning("Please train a model first from the Train Model page.")
    else:
        st.write("Upload a CSV containing a column named `text`, or paste multiple reviews below.")
        file = st.file_uploader("Upload reviews CSV", type=["csv"], key="bulk_file")
        bulk_text = st.text_area("Or paste one review per line", height=160,
                                 placeholder="Amazing product\nVery poor service\nThe package arrived today")
        if st.button("Analyze Reviews", type="primary"):
            reviews = []
            if file is not None:
                try:
                    bulk_df = pd.read_csv(file)
                    if "text" not in bulk_df.columns:
                        st.error("CSV must contain a 'text' column.")
                    else:
                        reviews = bulk_df["text"].dropna().astype(str).tolist()
                except Exception as e:
                    st.error(f"Could not read CSV: {e}")
            elif bulk_text.strip():
                reviews = [line.strip() for line in bulk_text.splitlines() if line.strip()]

            if reviews:
                cleaned = [clean_text(x) for x in reviews]
                valid_idx = [i for i, x in enumerate(cleaned) if x]
                if not valid_idx:
                    st.warning("No usable text found.")
                else:
                    features = st.session_state.vectorizer.transform([cleaned[i] for i in valid_idx])
                    predictions = st.session_state.model.predict(features)
                    result = pd.DataFrame({
                        "text": [reviews[i] for i in valid_idx],
                        "sentiment": predictions
                    })
                    st.session_state["bulk_results"] = result

        if "bulk_results" in st.session_state:
            result = st.session_state["bulk_results"]
            st.dataframe(result, use_container_width=True, hide_index=True)
            counts = result["sentiment"].value_counts().rename_axis("Sentiment").reset_index(name="Reviews")
            fig = px.pie(counts, names="Sentiment", values="Reviews", hole=.55,
                         color="Sentiment",
                         color_discrete_map={"positive":"#25c58a","negative":"#f05b72","neutral":"#8794ad"},
                         title="Sentiment breakdown")
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
            st.download_button(
                "⬇ Download analyzed reviews",
                result.to_csv(index=False).encode("utf-8"),
                file_name="sentiment_analysis_results.csv",
                mime="text/csv"
            )

# ---------------------------------------------------------
# ABOUT
# ---------------------------------------------------------
elif page == "About Project":
    st.markdown('<div class="section-title">About this NLP project</div>', unsafe_allow_html=True)
    st.markdown("""
    **Sentiment Analysis Studio** is a supervised machine-learning application that classifies
    English text into positive, negative or neutral sentiment.

    **Pipeline**
    1. Text input or labeled CSV dataset.
    2. Text normalization and cleaning.
    3. TF-IDF vectorization with unigrams and bigrams.
    4. Train a selected classifier.
    5. Evaluate on a held-out test set.
    6. Predict sentiment for individual or bulk reviews.

    **Important limitations**
    - The built-in dataset is a small demonstration dataset, not a benchmark.
    - Accuracy on this sample data is not evidence of real-world performance.
    - The baseline model is designed primarily for English text.
    - Sarcasm, mixed-language text, context and complex emotions may be misclassified.
    - For a serious deployment, train and validate on a large, representative, human-labeled dataset.
    """)
    st.info("Suggested next upgrade: use a larger real-world dataset such as IMDb reviews, then compare this TF-IDF baseline with a fine-tuned Transformer model.")

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#7785a5;font-size:.78rem;'>"
    "Sentiment Analysis Studio • Built with Python & Streamlit • Educational NLP project"
    "</div>",
    unsafe_allow_html=True
)
