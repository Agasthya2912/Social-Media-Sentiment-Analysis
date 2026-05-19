"""
Advanced Social Media Sentiment Analysis System
================================================
Main Streamlit Application Entry Point

Run with:  streamlit run main.py
"""

import streamlit as st
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sentiment Analysis System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem; font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header { color: #888; font-size: 1rem; margin-bottom: 1.5rem; }
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 12px; padding: 1.2rem; text-align: center;
        border: 1px solid rgba(102,126,234,0.2);
    }
    .positive-card {
        background: linear-gradient(135deg, #1e5631, #256a3a);
        border-left: 4px solid #28a745;
        border-radius: 8px; padding: 1rem; margin: 0.5rem 0;
        color: #ffffff; font-weight: 600;
    }
    .negative-card {
        background: linear-gradient(135deg, #8b0000, #a00018);
        border-left: 4px solid #dc3545;
        border-radius: 8px; padding: 1rem; margin: 0.5rem 0;
        color: #ffffff; font-weight: 600;
    }
    .neutral-card {
        background: linear-gradient(135deg, #7a6700, #8f7d00);
        border-left: 4px solid #ffc107;
        border-radius: 8px; padding: 1rem; margin: 0.5rem 0;
        color: #ffffff; font-weight: 600;
    }
    .insight-box {
        background: linear-gradient(135deg, #1e3a5f, #2a5a7f);
        border-left: 4px solid #4db8ff;
        border-radius: 8px; padding: 1rem; margin: 0.5rem 0;
        font-size: 0.95rem; color: white; font-weight: 500;
    }
    .keyword-chip {
        display: inline-block; padding: 3px 10px;
        border-radius: 20px; font-size: 0.8rem;
        margin: 2px; font-weight: 500;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px; background: rgba(102,126,234,0.05);
        border-radius: 12px; padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px; padding: 8px 20px; font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# ── Imports from project modules ──────────────────────────────────────────────
from preprocessing import TextPreprocessor
from model import SentimentModel
from analysis import BulkAnalyzer
from visualization import Visualizer
from insights import InsightsEngine

# ── Initialize session state ──────────────────────────────────────────────────
if "model" not in st.session_state:
    with st.spinner("Loading NLP models... (first run may take 30–60 seconds)"):
        st.session_state.model = SentimentModel()
        st.session_state.preprocessor = TextPreprocessor()
        st.session_state.analyzer = BulkAnalyzer(st.session_state.model, st.session_state.preprocessor)
        st.session_state.viz = Visualizer()
        st.session_state.insights_engine = InsightsEngine()

model        = st.session_state.model
preprocessor = st.session_state.preprocessor
analyzer     = st.session_state.analyzer
viz          = st.session_state.viz
insights_eng = st.session_state.insights_engine

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    model_choice = st.selectbox(
        "Classification Model",
        ["VADER + TextBlob (Fast)", "Logistic Regression (TF-IDF)", "Naive Bayes (BoW)"],
        index=0,
        help="Choose the underlying sentiment classifier"
    )
    show_preprocessing = st.checkbox("Show preprocessing steps", value=False)
    show_keywords      = st.checkbox("Show keyword analysis",     value=True)
    show_algorithms    = st.checkbox("Show algorithm details",    value=False)

    st.markdown("---")
    st.markdown("### 📘 About")
    st.markdown("""
**Pipeline:**
1. Text preprocessing (lowercase, stopwords, tokenize, lemmatize)
2. Feature engineering (TF-IDF / BoW)
3. Sentiment classification
4. Sarcasm & toxicity detection
5. Keyword extraction
6. Insights generation

**Models:** VADER · TextBlob · Logistic Regression · Naive Bayes
    """)
    st.markdown("---")
    st.caption("Sentiment Analysis System v1.0 | NLP + ML Project")

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">🧠 Advanced Sentiment Analysis System</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Social Media Data Mining · NLP · Machine Learning</p>', unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "💬 Single Comment",
    "📊 Bulk Analysis",
    "📈 Insights Dashboard",
    "🎓 Algorithm Reference"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Single Comment Analysis
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Single Comment Sentiment Analysis")
    st.markdown("Enter any social media comment to get instant, detailed sentiment analysis.")

    col_input, col_examples = st.columns([3, 1])

    with col_examples:
        st.markdown("**Quick examples:**")
        examples = {
            "Positive": "I absolutely love this product! Best purchase I've ever made. Highly recommend to everyone! 🎉",
            "Negative": "Terrible customer service. Complete waste of money. Never buying from them again.",
            "Neutral":  "The product arrived on time. It works as described. Nothing special.",
            "Sarcasm":  "Oh great, another update that breaks everything. Just what I needed.",
            "Emoji-heavy": "This is AMAZING 🔥🔥🔥 literally the best thing ever omg 😍😍",
        }
        for label, ex in examples.items():
            if st.button(label, key=f"ex_{label.lower().replace(' ', '_')}", use_container_width=True):
                st.session_state["single_comment"] = ex
                st.session_state["auto_analyze"] = True

    with col_input:
        if "single_comment" not in st.session_state:
            st.session_state["single_comment"] = ""
        comment = st.text_area(
            "Enter comment:",
            value=st.session_state["single_comment"],
            height=120,
            placeholder="Type or paste a social media comment here...",
            key="single_comment"
        )
        analyze_clicked = st.button("🔍 Analyze Sentiment", type="primary", use_container_width=True)
        if analyze_clicked:
            st.session_state["auto_analyze"] = True

    should_analyze = st.session_state.get("auto_analyze", False)
    if should_analyze:
        st.session_state["auto_analyze"] = False

    if should_analyze and comment.strip():
        with st.spinner("Analyzing..."):
            result = model.predict_single(comment, model_choice)

        # ── Result cards ──────────────────────────────────────────────────────
        st.markdown("---")
        r1, r2, r3, r4 = st.columns(4)

        sentiment_emoji = {"Positive": "✅", "Negative": "❌", "Neutral": "➖"}
        emoji = sentiment_emoji.get(result["sentiment"], "❓")
        card_class = result["sentiment"].lower() + "-card"

        with r1:
            st.metric("Sentiment", f"{emoji} {result['sentiment']}")
        with r2:
            st.metric("Confidence", f"{result['confidence']:.1%}")
        with r3:
            st.metric("Emotion", result.get("emotion", "N/A").title())
        with r4:
            st.metric("Sentiment Score", f"{result.get('score', 0):.3f}")

        # ── Flags ─────────────────────────────────────────────────────────────
        flags = []
        if result.get("sarcasm"):    flags.append("⚠️ Sarcasm Detected")
        if result.get("toxic"):      flags.append("🚫 Toxic Content")
        if result.get("spam"):       flags.append("📵 Possible Spam")
        if result.get("emoji_rich"): flags.append("😀 Emoji-rich Comment")
        if result.get("language") and result["language"] != "en":
            flags.append(f"🌐 Language: {result['language'].upper()}")
        if flags:
            st.warning("  |  ".join(flags))

        # ── Explanation ───────────────────────────────────────────────────────
        st.markdown(f'<div class="{card_class}"><b>Explanation:</b> {result["explanation"]}</div>', unsafe_allow_html=True)

        # ── Confidence gauge ──────────────────────────────────────────────────
        col_gauge, col_keywords = st.columns(2)
        with col_gauge:
            st.markdown("**Confidence breakdown:**")
            scores = result.get("all_scores", {"Positive": 0.33, "Negative": 0.33, "Neutral": 0.34})
            for sent, score in scores.items():
                color = "#28a745" if sent=="Positive" else "#dc3545" if sent=="Negative" else "#ffc107"
                st.markdown(f"**{sent}**")
                st.progress(score)
                st.caption(f"{score:.1%}")

        with col_keywords:
            if show_keywords:
                st.markdown("**Keywords driving prediction:**")
                pos_kw = result.get("positive_keywords", [])
                neg_kw = result.get("negative_keywords", [])
                if pos_kw:
                    st.markdown("🟢 Positive signals: " + " ".join(
                        [f'`{k}`' for k in pos_kw[:6]]
                    ))
                if neg_kw:
                    st.markdown("🔴 Negative signals: " + " ".join(
                        [f'`{k}`' for k in neg_kw[:6]]
                    ))

        # ── Preprocessing steps ───────────────────────────────────────────────
        if show_preprocessing:
            with st.expander("🔧 View preprocessing pipeline"):
                steps = preprocessor.show_steps(comment)
                for i, (step_name, step_output) in enumerate(steps.items(), 1):
                    st.markdown(f"**Step {i}: {step_name}**")
                    st.code(str(step_output), language="text")

        # ── Algorithm details ─────────────────────────────────────────────────
        if show_algorithms:
            with st.expander("🔬 Algorithm details"):
                st.markdown(f"""
**Model used:** {model_choice}
**Feature method:** TF-IDF weighted tokens
**Sarcasm detection:** Heuristic (negation + positive words pattern)
**Toxicity:** Keyword-based classifier with weighted scoring
**Emoji handling:** Unicode emoji mapped to sentiment polarity
                """)

    elif should_analyze:
        st.warning("Please enter a comment to analyze.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Bulk Analysis
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Bulk Comment Analysis")
    st.markdown("Upload a CSV/Excel file or paste comments below for batch analysis.")

    input_method = st.radio("Input method:", ["📁 Upload File", "✏️ Paste Comments", "📋 Use Sample Dataset"], horizontal=True)

    df_input = None

    if input_method == "📁 Upload File":
        uploaded = st.file_uploader(
            "Upload CSV or Excel file",
            type=["csv", "xlsx", "xls"],
            help="File must contain a 'Comment' column. Optional: 'Username', 'Timestamp' columns."
        )
        if uploaded:
            try:
                if uploaded.name.endswith(".csv"):
                    df_input = pd.read_csv(uploaded)
                else:
                    df_input = pd.read_excel(uploaded)
                st.success(f"✅ Loaded {len(df_input)} rows. Columns: {list(df_input.columns)}")
                st.dataframe(df_input.head(5), use_container_width=True)

                # Auto-map column
                cols = [c.lower() for c in df_input.columns]
                if "comment" not in cols:
                    comment_col = st.selectbox("Select the comment column:", df_input.columns)
                    df_input = df_input.rename(columns={comment_col: "Comment"})
            except Exception as e:
                st.error(f"Error reading file: {e}")

    elif input_method == "✏️ Paste Comments":
        pasted = st.text_area(
            "Paste comments (one per line):",
            height=200,
            placeholder="I love this product!\nTerrible service, never coming back.\nOkay, nothing special.\n..."
        )
        if pasted.strip():
            lines = [l.strip() for l in pasted.strip().split("\n") if l.strip()]
            df_input = pd.DataFrame({"Comment": lines})
            st.success(f"✅ {len(df_input)} comments ready for analysis.")

    elif input_method == "📋 Use Sample Dataset":
        from dataset.sample_data import get_sample_df
        df_input = get_sample_df()
        st.success(f"✅ Loaded sample dataset: {len(df_input)} comments.")
        st.dataframe(df_input.head(8), use_container_width=True)

    if df_input is not None and len(df_input) > 0:
        st.markdown("---")
        col_run, col_info = st.columns([2, 3])
        with col_run:
            run_bulk = st.button("🚀 Run Bulk Analysis", type="primary", use_container_width=True)
        with col_info:
            st.info(f"Will analyze **{len(df_input)}** comments using **{model_choice}**")

        if run_bulk:
            progress_bar = st.progress(0)
            status_text  = st.empty()

            with st.spinner("Running analysis pipeline..."):
                results_df = analyzer.analyze_bulk(
                    df_input,
                    model_choice,
                    progress_callback=lambda i, total: (
                        progress_bar.progress(i / total),
                        status_text.text(f"Processing comment {i}/{total}...")
                    )
                )

            progress_bar.progress(1.0)
            status_text.text("✅ Analysis complete!")
            st.session_state["bulk_results"] = results_df

            # ── Summary metrics ────────────────────────────────────────────────
            st.markdown("### 📊 Summary Results")
            total   = len(results_df)
            pos_cnt = (results_df["Sentiment"] == "Positive").sum()
            neg_cnt = (results_df["Sentiment"] == "Negative").sum()
            neu_cnt = (results_df["Sentiment"] == "Neutral").sum()
            avg_conf = results_df["Confidence"].mean()

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Total",    total)
            m2.metric("✅ Positive", f"{pos_cnt} ({pos_cnt/total:.0%})")
            m3.metric("❌ Negative", f"{neg_cnt} ({neg_cnt/total:.0%})")
            m4.metric("➖ Neutral",  f"{neu_cnt} ({neu_cnt/total:.0%})")
            m5.metric("Avg Confidence", f"{avg_conf:.1%}")

            # ── Charts ─────────────────────────────────────────────────────────
            st.markdown("### 📈 Visualizations")
            c1, c2 = st.columns(2)
            with c1:
                fig_pie = viz.sentiment_pie(results_df)
                st.plotly_chart(fig_pie, use_container_width=True)
            with c2:
                fig_bar = viz.sentiment_bar(results_df)
                st.plotly_chart(fig_bar, use_container_width=True)

            # Trend chart if timestamp exists
            if "Timestamp" in results_df.columns:
                st.markdown("### 📅 Sentiment Over Time")
                fig_trend = viz.sentiment_trend(results_df)
                st.plotly_chart(fig_trend, use_container_width=True)

            # ── Results table ──────────────────────────────────────────────────
            st.markdown("### 📋 Comment-level Results")
            display_cols = ["Comment", "Sentiment", "Confidence", "Score", "Emotion"]
            display_cols = [c for c in display_cols if c in results_df.columns]
            st.dataframe(
                results_df[display_cols].style.applymap(
                    lambda v: "background-color: #1e5631; color: white; font-weight: bold;" if v == "Positive"
                             else "background-color: #8b0000; color: white; font-weight: bold;" if v == "Negative"
                             else "",
                    subset=["Sentiment"]
                ),
                use_container_width=True,
                height=350
            )

            # ── Download ───────────────────────────────────────────────────────
            csv_data = results_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Results CSV",
                data=csv_data,
                file_name="sentiment_results.csv",
                mime="text/csv",
                use_container_width=True
            )

            st.info("💡 Switch to the **Insights Dashboard** tab for deeper analysis.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Insights Dashboard
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Insights Dashboard")

    if "bulk_results" not in st.session_state:
        st.info("👆 Run a Bulk Analysis first to populate this dashboard.")
    else:
        results_df = st.session_state["bulk_results"]
        insights   = insights_eng.generate(results_df)

        # ── Performance rating ─────────────────────────────────────────────────
        rating = insights["performance_rating"]
        rating_color = {"Good": "🟢", "Average": "🟡", "Poor": "🔴"}.get(rating, "⚪")
        st.markdown(f"## {rating_color} Post Performance: **{rating}**")

        # ── KPI cards ──────────────────────────────────────────────────────────
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Engagement Quality",   insights["engagement_quality"])
        k2.metric("Dominant Emotion",     insights["dominant_emotion"].title())
        k3.metric("Sentiment Score",      f"{insights['sentiment_score']:.3f}")
        k4.metric("Toxicity Rate",        f"{insights['toxicity_rate']:.1%}")

        # ── Insights text ──────────────────────────────────────────────────────
        st.markdown("### 💡 AI Insights")
        for insight in insights["insights"]:
            icon = "✅" if "positive" in insight.lower() or "great" in insight.lower() or "strong" in insight.lower() \
                  else "⚠️" if "negative" in insight.lower() or "concern" in insight.lower() \
                  else "ℹ️"
            st.markdown(f'<div class="insight-box">{icon} {insight}</div>', unsafe_allow_html=True)

        # ── Suggestions ────────────────────────────────────────────────────────
        st.markdown("### 🎯 Recommendations")
        for i, sug in enumerate(insights["suggestions"], 1):
            st.markdown(f"**{i}.** {sug}")

        # ── Advanced charts ────────────────────────────────────────────────────
        st.markdown("### 📊 Advanced Visualizations")
        v1, v2 = st.columns(2)
        with v1:
            fig_emotion = viz.emotion_chart(results_df)
            st.plotly_chart(fig_emotion, use_container_width=True)
        with v2:
            fig_conf = viz.confidence_distribution(results_df)
            st.plotly_chart(fig_conf, use_container_width=True)

        # ── Keyword analysis ───────────────────────────────────────────────────
        st.markdown("### 🔑 Keyword Analysis")
        kw1, kw2 = st.columns(2)
        with kw1:
            st.markdown("**Top Positive Keywords**")
            for kw, freq in insights["top_positive_keywords"][:10]:
                st.markdown(f"🟢 `{kw}` — frequency: {freq}")
        with kw2:
            st.markdown("**Top Negative Keywords**")
            for kw, freq in insights["top_negative_keywords"][:10]:
                st.markdown(f"🔴 `{kw}` — frequency: {freq}")

        # ── Evaluation metrics ─────────────────────────────────────────────────
        st.markdown("### 🧪 Model Evaluation Metrics")
        metrics = insights_eng.get_eval_metrics(results_df)
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Accuracy (est.)",  f"{metrics['accuracy']:.2%}")
        e2.metric("Precision (est.)", f"{metrics['precision']:.2%}")
        e3.metric("Recall (est.)",    f"{metrics['recall']:.2%}")
        e4.metric("F1-Score (est.)",  f"{metrics['f1']:.2%}")

        with st.expander("📖 About these metrics"):
            st.markdown("""
**Accuracy** — proportion of all predictions that are correct
**Precision** — of all Positive predictions, how many were actually Positive
**Recall** — of all actual Positives, how many did we find
**F1-Score** — harmonic mean of Precision and Recall (best overall metric)

> Note: These are estimated from model confidence scores since we don't have ground-truth labels for user-provided data.
            """)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Algorithm Reference
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Algorithm & Academic Reference")
    st.markdown("Complete technical reference for viva and project documentation.")

    with st.expander("📐 NLP Preprocessing Pipeline", expanded=True):
        st.markdown("""
| Step | Operation | Purpose |
|------|-----------|---------|
| 1 | **Lowercasing** | Normalize case (`Hello` → `hello`) |
| 2 | **URL/mention removal** | Strip `http://...`, `@user`, `#hashtag` |
| 3 | **Emoji to text** | 😊 → `:happy_face:` |
| 4 | **Punctuation removal** | Remove non-alphabetic noise |
| 5 | **Tokenization** | Split into word tokens |
| 6 | **Stopword removal** | Remove `the`, `is`, `at`, etc. |
| 7 | **Lemmatization** | `running` → `run`, `better` → `good` |
| 8 | **Stemming** | `running` → `run` (Porter Stemmer) |
        """)

    with st.expander("⚙️ Feature Engineering"):
        st.markdown("""
**TF-IDF (Term Frequency-Inverse Document Frequency)**
- TF(t,d) = count of term t in document d / total terms in d
- IDF(t) = log(N / df(t)) where N = total docs, df(t) = docs containing t
- Score = TF × IDF — rewards words common in a doc but rare overall

**Bag of Words (BoW)**
- Represents each document as a vector of word counts
- Simpler than TF-IDF but loses term importance weighting
        """)

    with st.expander("🤖 Classification Models"):
        st.markdown("""
**VADER (Valence Aware Dictionary and sEntiment Reasoner)**
- Rule-based model designed specifically for social media text
- Handles slang, emoji, capitalization, punctuation
- Returns compound score: ≥ 0.05 = Positive, ≤ -0.05 = Negative

**Logistic Regression (with TF-IDF)**
- Binary/multiclass classifier using sigmoid/softmax
- Trains on TF-IDF feature matrix
- Fast inference, high interpretability

**Naive Bayes (Multinomial, with BoW)**
- Probabilistic model based on Bayes theorem
- P(class|doc) ∝ P(doc|class) × P(class)
- Excellent baseline for text classification

**TextBlob**
- Pattern-based NLP library
- Returns polarity (−1 to +1) and subjectivity (0 to 1)
        """)

    with st.expander("📏 Evaluation Metrics"):
        st.markdown("""
| Metric | Formula | Use when |
|--------|---------|---------|
| **Accuracy** | (TP+TN)/(TP+TN+FP+FN) | Balanced classes |
| **Precision** | TP/(TP+FP) | False positives are costly |
| **Recall** | TP/(TP+FN) | False negatives are costly |
| **F1-Score** | 2×(P×R)/(P+R) | Imbalanced classes |
| **AUC-ROC** | Area under ROC curve | Probabilistic ranking |
        """)

    with st.expander("🔍 Extra Features"):
        st.markdown("""
**Sarcasm Detection (Heuristic)**
- Detects negation words followed by highly positive adjectives
- Patterns like `oh great`, `just what I needed`, `wow thanks`

**Toxicity Detection**
- Keyword-based weighted scoring
- Flags hate speech, profanity, and aggressive language

**Spam Filtering**
- Detects repetitive patterns, excessive caps, and promotional keywords

**Emoji Sentiment**
- Maps Unicode emoji to sentiment polarity using emoji library
- Contributes to overall sentiment score

**Language Detection**
- Uses `langdetect` library to identify comment language
        """)
