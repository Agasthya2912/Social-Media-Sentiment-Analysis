"""
model.py — Sentiment Classification Engine
===========================================
Implements multiple classifiers:
  • VADER (rule-based, social-media optimised)
  • TextBlob (pattern-based)
  • Logistic Regression with TF-IDF
  • Naive Bayes with Bag-of-Words

All classifiers return a unified result dict.
"""

import re
import math
from preprocessing import TextPreprocessor

# ── VADER ─────────────────────────────────────────────────────────────────────
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    try:
        import nltk
        nltk.download("vader_lexicon", quiet=True)
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        VADER_AVAILABLE = True
    except Exception:
        VADER_AVAILABLE = False

# ── TextBlob ──────────────────────────────────────────────────────────────────
try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False

# ── scikit-learn ──────────────────────────────────────────────────────────────
try:
    from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import LabelEncoder
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


# ── Toxicity keyword list ─────────────────────────────────────────────────────
TOXIC_WORDS = {
    "hate", "stupid", "idiot", "dumb", "moron", "trash", "garbage", "awful",
    "horrible", "disgusting", "pathetic", "loser", "failure", "worthless",
    "useless", "terrible", "worst", "scam", "fraud", "liar", "cheat",
    "scammer", "fake", "clickbait", "spam", "crap", "sucks", "suck",
    "disgusting", "vile", "nasty", "toxic", "dangerous", "evil",
}

SPAM_PATTERNS = [
    r"follow me", r"check my profile", r"buy now", r"click here",
    r"free money", r"make money fast", r"earn \$", r"dm me",
    r"subscribe to my", r"visit my channel",
]

SARCASM_PATTERNS = [
    r"\boh great\b", r"\bjust what (i|we) needed\b", r"\bwow thanks\b",
    r"\boh sure\b", r"\byeah right\b", r"\bso helpful\b.*\bno\b",
    r"\btotally\b.*\b(not|never)\b", r"\bwhat a (surprise|shock)\b",
]

EMOTION_MAP = {
    "joy":      ["love", "happy", "great", "awesome", "wonderful", "amazing", "best",
                 "excellent", "fantastic", "brilliant", "incredible", "joyful"],
    "anger":    ["angry", "furious", "hate", "rage", "mad", "frustrated", "annoyed",
                 "outraged", "livid", "infuriated"],
    "sadness":  ["sad", "disappointed", "depressed", "unhappy", "miserable", "sorry",
                 "unfortunate", "regret", "shame", "awful"],
    "fear":     ["scared", "afraid", "worried", "anxious", "terrified", "nervous",
                 "panic", "dread", "horrified"],
    "surprise": ["wow", "omg", "shocked", "unbelievable", "unexpected", "incredible",
                 "astonished", "amazed", "cannot believe"],
    "disgust":  ["disgusting", "gross", "revolting", "nasty", "repulsive", "vile",
                 "appalling", "horrible", "dreadful"],
}


class SentimentModel:
    """Unified sentiment classifier supporting multiple backends."""

    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self._vader = None
        self._lr_pipeline  = None
        self._nb_pipeline  = None

        if VADER_AVAILABLE:
            try:
                self._vader = SentimentIntensityAnalyzer()
            except Exception:
                pass

        if SKLEARN_AVAILABLE:
            self._build_sklearn_models()

    # ── Model building ─────────────────────────────────────────────────────────

    def _build_sklearn_models(self):
        """Train lightweight models on Twitter Sentiment140 dataset with fallback."""
        try:
            # Try loading real Twitter Sentiment140 dataset first
            from dataset.sample_data import load_twitter_sentiment140
            df_real = load_twitter_sentiment140(limit=1000)
            if len(df_real) > 0:
                # Check: must have at least 2 unique classes for classification
                unique_classes = df_real["Sentiment"].nunique()
                if unique_classes < 2:
                    raise ValueError(f"Only {unique_classes} class(es) found, need at least 2")
                
                texts = df_real["Comment"].astype(str).tolist()
                labels = df_real["Sentiment"].tolist()
                print(f"✓ Training on {len(texts)} real tweets from Twitter Sentiment140...")
            else:
                raise ValueError("Twitter Sentiment140 dataset returned empty")
        except Exception as e:
            print(f"ℹ Falling back to augmented seed data: {str(e)[:60]}...")
            try:
                from dataset.sample_data import get_large_sample_df
                sample_df = get_large_sample_df(1000, with_timestamps=False)
                texts = sample_df["Comment"].astype(str).tolist()

                # Robust label assignment via keyword heuristics
                labels = []
                for text in texts:
                    low = text.lower()
                    if any(w in low for w in ["terrible", "horrible", "worst", "awful", "disgusting", "hate", "scam", "fraud", "liar", "pathetic", "useless"]):
                        labels.append("Negative")
                    elif any(w in low for w in ["love", "amazing", "excellent", "best", "wonderful", "great", "happy", "fantastic", "brilliant", "incredible", "awesome"]):
                        labels.append("Positive")
                    else:
                        labels.append("Neutral")

                processed = [self.preprocessor.preprocess(t) for t in texts]
                print(f"✓ Training on {len(texts)} augmented seed samples...")
            except Exception as e2:
                # Fallback to hardcoded seed statements
                seed_texts = [
                    "love this amazing product best ever wonderful",
                    "absolutely brilliant fantastic excellent highly recommend",
                    "great quality perfect really happy satisfied",
                    "outstanding performance incredible results very pleased",
                    "superb excellent good nice impressive",
                    "wonderful experience really enjoyed totally worth it",
                    "amazing content very helpful informative loved it",
                    "best purchase happy great deal satisfied recommend",
                    "positive experience excellent service highly satisfied",
                    "incredible product loved every single thing",
                    "terrible awful hate this worst ever regret",
                    "horrible disgusting very disappointed complete waste",
                    "awful experience never again total disappointment",
                    "broken product terrible quality money waste",
                    "frustrated angry poor service bad experience",
                    "useless garbage scam misleading terrible",
                    "worst purchase regret completely disappointed",
                    "negative experience bad quality not worth",
                    "hate this terrible worst mistake never recommend",
                    "dreadful product awful service disappointed upset",
                    "okay nothing special average decent mediocre",
                    "it arrived works described nothing extraordinary",
                    "standard product average quality meets expectations",
                    "neutral experience neither good nor bad okay",
                    "received item works fine average quality",
                    "typical product does what it says nothing more",
                    "arrived on time quality acceptable average product",
                    "okay product nothing special meets basic needs",
                    "standard service okay nothing impressive mediocre",
                    "average experience nothing to complain about",
                ]
                texts = seed_texts
                labels = (["Positive"] * 10 + ["Negative"] * 10 + ["Neutral"] * 10)
                processed = [self.preprocessor.preprocess(t) for t in seed_texts]
                print(f"✓ Training on {len(texts)} hardcoded seed samples...")

        processed = [self.preprocessor.preprocess(t) for t in texts]

        self._lr_pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ("clf",   LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ])
        self._lr_pipeline.fit(processed, labels)

        self._nb_pipeline = Pipeline([
            ("bow", CountVectorizer(max_features=5000, ngram_range=(1, 2))),
            ("clf", MultinomialNB(alpha=1.0)),
        ])
        self._nb_pipeline.fit(processed, labels)

    # ── Unified prediction ──────────────────────────────────────────────────────

    def predict_single(self, text: str, model_choice: str = "VADER + TextBlob (Fast)") -> dict:
        """Return full analysis dict for one comment."""
        if "Logistic Regression" in model_choice:
            base = self._predict_sklearn(text, "lr")
        elif "Naive Bayes" in model_choice:
            base = self._predict_sklearn(text, "nb")
        else:
            base = self._predict_vader_textblob(text)

        # Augment with extras
        base["sarcasm"]          = self._detect_sarcasm(text)
        base["toxic"]            = self._detect_toxic(text)
        base["spam"]             = self._detect_spam(text)
        base["emoji_rich"]       = self.preprocessor.has_emoji(text)
        base["language"]         = self.preprocessor.detect_language(text)
        base["emotion"]          = self._detect_emotion(text)
        base["positive_keywords"], base["negative_keywords"] = self._extract_keywords(text)
        base["explanation"]      = self._build_explanation(base)
        return base

    # ── Individual backends ─────────────────────────────────────────────────────

    def _predict_vader_textblob(self, text: str) -> dict:
        preprocessed = self.preprocessor.preprocess_for_vader(text)

        # VADER
        if self._vader:
            scores = self._vader.polarity_scores(preprocessed)
            compound = scores["compound"]
            pos_s, neg_s, neu_s = scores["pos"], scores["neg"], scores["neu"]
        else:
            compound = 0.0
            pos_s = neg_s = neu_s = 0.33

        # TextBlob
        tb_polarity = 0.0
        if TEXTBLOB_AVAILABLE:
            try:
                blob = TextBlob(preprocessed)
                tb_polarity = blob.sentiment.polarity
            except Exception:
                pass

        # Combine VADER (70%) + TextBlob (30%)
        combined = 0.7 * compound + 0.3 * tb_polarity

        if combined >= 0.05:
            sentiment   = "Positive"
            confidence  = min(0.99, 0.5 + abs(combined))
        elif combined <= -0.05:
            sentiment   = "Negative"
            confidence  = min(0.99, 0.5 + abs(combined))
        else:
            sentiment   = "Neutral"
            confidence  = max(0.5, 1.0 - abs(combined) * 2)

        all_scores = {
            "Positive": round(max(0, pos_s if self._vader else (combined if combined > 0 else 0)), 3),
            "Negative": round(max(0, neg_s if self._vader else (-combined if combined < 0 else 0)), 3),
            "Neutral":  round(max(0, neu_s if self._vader else (1 - abs(combined))), 3),
        }

        return {
            "sentiment":  sentiment,
            "confidence": round(confidence, 3),
            "score":      round(combined, 4),
            "all_scores": all_scores,
        }

    def _predict_sklearn(self, text: str, which: str = "lr") -> dict:
        pipe = self._lr_pipeline if which == "lr" else self._nb_pipeline
        if pipe is None:
            return self._predict_vader_textblob(text)

        processed = self.preprocessor.preprocess(text)
        try:
            pred   = pipe.predict([processed])[0]
            proba  = pipe.predict_proba([processed])[0]
            labels = pipe.classes_
            scores = {label: round(float(p), 3) for label, p in zip(labels, proba)}
            conf   = max(proba)
            score_map = {"Positive": 1, "Neutral": 0, "Negative": -1}
            weighted = sum(score_map.get(l, 0) * p for l, p in zip(labels, proba))
        except Exception:
            return self._predict_vader_textblob(text)

        return {
            "sentiment":  pred,
            "confidence": round(float(conf), 3),
            "score":      round(float(weighted), 4),
            "all_scores": scores,
        }

    # ── Extra detectors ─────────────────────────────────────────────────────────

    def _detect_sarcasm(self, text: str) -> bool:
        t = text.lower()
        return any(re.search(p, t) for p in SARCASM_PATTERNS)

    def _detect_toxic(self, text: str) -> bool:
        tokens = set(re.findall(r"\w+", text.lower()))
        return len(tokens & TOXIC_WORDS) >= 2

    def _detect_spam(self, text: str) -> bool:
        t = text.lower()
        if sum(1 for c in text if c.isupper()) / max(len(text), 1) > 0.4:
            return True
        return any(re.search(p, t) for p in SPAM_PATTERNS)

    def _detect_emotion(self, text: str) -> str:
        t = text.lower()
        emotion_scores = {e: 0 for e in EMOTION_MAP}
        for emotion, words in EMOTION_MAP.items():
            for w in words:
                if w in t:
                    emotion_scores[emotion] += 1
        best = max(emotion_scores, key=emotion_scores.get)
        return best if emotion_scores[best] > 0 else "neutral"

    def _extract_keywords(self, text: str) -> tuple:
        positive_words = {
            "love", "great", "amazing", "awesome", "excellent", "fantastic",
            "wonderful", "brilliant", "perfect", "best", "good", "nice",
            "happy", "helpful", "incredible", "outstanding", "superb",
            "recommend", "enjoy", "satisfied", "pleased", "impressed",
        }
        negative_words = {
            "hate", "terrible", "awful", "horrible", "worst", "bad",
            "poor", "disappointing", "useless", "waste", "broken",
            "scam", "fraud", "terrible", "garbage", "trash", "regret",
            "disappointed", "frustrating", "annoying", "angry",
        }
        tokens = set(re.findall(r"\b[a-z]+\b", text.lower()))
        return (
            sorted(tokens & positive_words),
            sorted(tokens & negative_words),
        )

    def _build_explanation(self, result: dict) -> str:
        sentiment  = result["sentiment"]
        confidence = result["confidence"]
        pos_kw     = result.get("positive_keywords", [])
        neg_kw     = result.get("negative_keywords", [])
        sarcasm    = result.get("sarcasm", False)
        toxic      = result.get("toxic", False)
        emoji_rich = result.get("emoji_rich", False)
        emotion    = result.get("emotion", "neutral")

        conf_word = "high" if confidence > 0.8 else "moderate" if confidence > 0.6 else "low"

        parts = [f"Classified as {sentiment} with {conf_word} confidence ({confidence:.0%})."]

        if pos_kw:
            parts.append(f"Strong positive signals: {', '.join(pos_kw[:3])}.")
        if neg_kw:
            parts.append(f"Negative indicators: {', '.join(neg_kw[:3])}.")
        if sarcasm:
            parts.append("Sarcasm pattern detected — sentiment may be inverted.")
        if toxic:
            parts.append("Toxic or aggressive language detected.")
        if emoji_rich:
            parts.append("Emoji content contributed to the polarity score.")
        if emotion != "neutral":
            parts.append(f"Dominant emotion detected: {emotion}.")

        return " ".join(parts)
