# 🧠 Advanced Social Media Sentiment Analysis System

A full-stack NLP + Machine Learning web application for social media comment sentiment analysis.
Built with **Streamlit**, **VADER**, **TextBlob**, **scikit-learn**, and **Plotly**.

---

## 🚀 Quick Start

### 1. Install Python (3.8 or higher)
Download from https://www.python.org/downloads/

### 2. Clone or extract the project
```bash
cd sentiment_app
```

### 3. Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the application
```bash
streamlit run main.py
```

The app will open automatically at **http://localhost:8501**

---

## 📂 Project Structure

```
sentiment_app/
│
├── main.py              ← Streamlit UI (all 4 tabs)
├── preprocessing.py     ← Full NLP preprocessing pipeline
├── model.py             ← Sentiment classifiers (VADER, TextBlob, LR, NB)
├── analysis.py          ← Bulk DataFrame analysis engine
├── visualization.py     ← Plotly charts & word clouds
├── insights.py          ← AI insights & recommendations
├── requirements.txt     ← Python dependencies
│
├── dataset/
│   ├── __init__.py
│   ├── sample_data.py   ← 50 labelled sample comments
│   └── sample_comments.csv  (auto-generated on first run)
│
└── uploads/             ← Folder for user-uploaded files
```

---

## 🎯 Features

### Tab 1 — Single Comment Analysis
- Enter any comment → instant results
- Sentiment: Positive / Negative / Neutral
- Confidence score with visual gauge
- Dominant emotion detection
- Sarcasm detection (heuristic)
- Toxicity flagging
- Spam detection
- Emoji sentiment handling
- Language detection
- Keyword-level explanation
- Full NLP preprocessing trace

### Tab 2 — Bulk Analysis
- Upload CSV / Excel file or paste comments
- Load built-in 50-comment sample dataset
- Progress bar for large datasets
- Sentiment distribution charts (pie, bar)
- Word clouds (all / positive / negative)
- Trend chart (if timestamps exist)
- Download results as CSV

### Tab 3 — Insights Dashboard
- Post performance rating: Good / Average / Poor
- Engagement quality score: High / Medium / Low
- Overall sentiment score (−1 to +1)
- Toxicity, spam, sarcasm rates
- AI-generated insights (5–7 bullet points)
- Actionable recommendations
- Top positive & negative keywords
- Estimated accuracy, precision, recall, F1

### Tab 4 — Algorithm Reference
- Full preprocessing pipeline table
- TF-IDF and BoW formula explanations
- Model comparison (VADER vs LR vs NB)
- Evaluation metric definitions
- Extra feature descriptions (sarcasm, toxicity, etc.)

---

## ⚙️ Models & Algorithms

| Model | Type | Feature | Notes |
|-------|------|---------|-------|
| VADER + TextBlob | Rule-based | Raw text | Best for social media slang/emoji |
| Logistic Regression | ML | TF-IDF | High accuracy, interpretable |
| Naive Bayes | ML | Bag-of-Words | Fast, good baseline |

Switch between models in the **sidebar** on the left.

---

## 📊 NLP Pipeline

1. **Lowercasing** — normalise case
2. **URL removal** — strip `http://...` links
3. **@mention & #hashtag removal**
4. **Emoji → text** — 😊 → `:smiling_face:`
5. **Slang expansion** — `lol` → `laughing`
6. **Punctuation removal**
7. **Tokenization** — split into words
8. **Stopword removal** — drop `the`, `is`, etc.
9. **Lemmatization** — `running` → `run`
10. **Stemming** — `running` → `run` (Porter)

---

## 📥 Input File Format

For bulk analysis, your CSV/Excel file should contain:

| Comment | Username (optional) | Timestamp (optional) |
|---------|--------------------|--------------------|
| Great product! | user123 | 2024-01-15 10:30:00 |
| Terrible service | user456 | 2024-01-15 11:00:00 |

Only the **Comment** column is required.

---

## 🧪 Troubleshooting

**NLTK data not found:**
```python
import nltk
nltk.download('all')
```

**vaderSentiment not found:**
```bash
pip install vaderSentiment
```

**Emoji library issues:**
```bash
pip install emoji --upgrade
```

**Port already in use:**
```bash
streamlit run main.py --server.port 8502
```

---

## 🎓 Academic Notes

This project demonstrates:
- **Data Mining Pipeline** — end-to-end from raw text to insights
- **NLP Integration** — preprocessing, feature engineering, classification
- **ML Model Comparison** — rule-based vs. statistical vs. probabilistic
- **Explainability** — keyword-level reasoning for each prediction
- **Evaluation** — accuracy, precision, recall, F1-score

### Key Algorithms Explained

**VADER** — Designed specifically for social media. Handles capitalisation (GREAT vs great), exclamation marks, slang, and emoji. Returns compound score from −1 (most negative) to +1 (most positive).

**TF-IDF** — Term Frequency × Inverse Document Frequency. Rewards words that are frequent in a document but rare in the overall corpus. Used as input features for Logistic Regression.

**Logistic Regression** — Applies the sigmoid function to a linear combination of TF-IDF features to predict class probabilities. Highly interpretable via feature weights.

**Naive Bayes** — Applies Bayes theorem with conditional independence assumption. P(sentiment | words) ∝ P(words | sentiment) × P(sentiment). Fast training, strong baseline.

---

## 📝 License
Academic / Educational use — free to use, modify, and extend.
