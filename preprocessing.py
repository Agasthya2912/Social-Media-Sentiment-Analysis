"""
preprocessing.py — Text Preprocessing Pipeline
================================================
Handles all NLP preprocessing steps:
  • Lowercasing
  • URL / mention / hashtag removal
  • Emoji to text conversion
  • Punctuation removal
  • Tokenization
  • Stopword removal
  • Lemmatization & Stemming
"""

import re
import string
from collections import OrderedDict

# ── Optional heavy imports ────────────────────────────────────────────────────
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import WordNetLemmatizer, PorterStemmer

    # Auto-download required corpora
    for pkg in ["punkt", "stopwords", "wordnet", "averaged_perceptron_tagger",
                "punkt_tab", "omw-1.4"]:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

try:
    import emoji
    EMOJI_AVAILABLE = True
except ImportError:
    EMOJI_AVAILABLE = False

try:
    from langdetect import detect as lang_detect
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False


# ── Common social-media slang expansions ─────────────────────────────────────
SLANG_DICT = {
    "lol": "laughing", "omg": "oh my god", "idk": "i do not know",
    "tbh": "to be honest", "imo": "in my opinion", "brb": "be right back",
    "btw": "by the way", "ngl": "not gonna lie", "smh": "shaking my head",
    "irl": "in real life", "fyi": "for your information", "icymi": "in case you missed it",
    "goat": "greatest of all time", "lit": "excellent", "fire": "excellent",
    "slay": "excellent", "lowkey": "somewhat", "highkey": "very",
    "mid": "mediocre", "bussin": "very good", "sus": "suspicious",
    "no cap": "honestly", "cap": "lie", "vibe": "atmosphere",
    "stan": "big fan", "salty": "bitter", "extra": "over the top",
    "shade": "disrespect", "tea": "gossip", "woke": "aware",
    "basic": "ordinary", "savage": "ruthless", "petty": "small-minded",
    "flex": "show off", "ghost": "ignore", "cancel": "boycott",
    "cringe": "embarrassing", "iconic": "legendary", "queen": "admirable person",
}

# ── Stopwords fallback (if NLTK not available) ───────────────────────────────
FALLBACK_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
    "at", "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "s", "t", "can",
    "will", "just", "don", "should", "now", "d", "ll", "m", "o", "re", "ve",
    "y", "ain", "couldn", "didn", "doesn", "hadn", "hasn", "haven", "isn",
    "ma", "mightn", "mustn", "needn", "shan", "shouldn", "wasn", "weren",
    "won", "wouldn",
}


class TextPreprocessor:
    """Full NLP preprocessing pipeline for social-media comment analysis."""

    def __init__(self):
        if NLTK_AVAILABLE:
            self.lemmatizer = WordNetLemmatizer()
            self.stemmer    = PorterStemmer()
            try:
                self.stop_words = set(stopwords.words("english"))
            except Exception:
                self.stop_words = FALLBACK_STOPWORDS
        else:
            self.lemmatizer = None
            self.stemmer    = None
            self.stop_words = FALLBACK_STOPWORDS

    # ── Public API ─────────────────────────────────────────────────────────────

    def preprocess(self, text: str, keep_emoji_sentiment: bool = True) -> str:
        """Full pipeline → returns cleaned string ready for vectorizer."""
        text = self._lowercase(text)
        text = self._remove_urls(text)
        text = self._remove_mentions_hashtags(text)
        if keep_emoji_sentiment:
            text = self._emoji_to_text(text)
        else:
            text = self._remove_emoji(text)
        text = self._expand_slang(text)
        text = self._remove_punctuation(text)
        tokens = self._tokenize(text)
        tokens = self._remove_stopwords(tokens)
        tokens = self._lemmatize(tokens)
        return " ".join(tokens)

    def preprocess_for_vader(self, text: str) -> str:
        """Lighter preprocessing — VADER works better with more original text."""
        text = self._remove_urls(text)
        text = self._remove_mentions_hashtags(text)
        text = self._expand_slang(text)
        return text.strip()

    def show_steps(self, text: str) -> dict:
        """Return an OrderedDict of step → result for display in UI."""
        steps = OrderedDict()
        steps["Original text"] = text

        t = self._lowercase(text)
        steps["Lowercased"] = t

        t = self._remove_urls(t)
        steps["URLs removed"] = t

        t = self._remove_mentions_hashtags(t)
        steps["@mentions & #hashtags removed"] = t

        t_emoji = self._emoji_to_text(t)
        steps["Emoji → text"] = t_emoji
        t = t_emoji

        t = self._expand_slang(t)
        steps["Slang expanded"] = t

        t = self._remove_punctuation(t)
        steps["Punctuation removed"] = t

        tokens = self._tokenize(t)
        steps["Tokenized"] = tokens

        tokens = self._remove_stopwords(tokens)
        steps["Stopwords removed"] = tokens

        if self.lemmatizer:
            lemmas = self._lemmatize(tokens)
            steps["Lemmatized"] = lemmas
            stems = [self.stemmer.stem(w) for w in lemmas] if self.stemmer else lemmas
            steps["Stemmed"] = stems

        steps["Final output"] = " ".join(tokens)
        return steps

    def detect_language(self, text: str) -> str:
        if LANGDETECT_AVAILABLE and len(text.strip()) > 10:
            try:
                return lang_detect(text)
            except Exception:
                pass
        return "en"

    def has_emoji(self, text: str) -> bool:
        if EMOJI_AVAILABLE:
            return any(c in emoji.EMOJI_DATA for c in text)
        return bool(re.search(r'[\U0001F300-\U0001FFFF]', text))

    # ── Private helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _lowercase(text: str) -> str:
        return text.lower()

    @staticmethod
    def _remove_urls(text: str) -> str:
        return re.sub(r"http\S+|www\.\S+", "", text)

    @staticmethod
    def _remove_mentions_hashtags(text: str) -> str:
        text = re.sub(r"@\w+", "", text)   # @mentions
        text = re.sub(r"#\w+", "", text)   # #hashtags
        return text

    @staticmethod
    def _emoji_to_text(text: str) -> str:
        if EMOJI_AVAILABLE:
            try:
                return emoji.demojize(text, delimiters=(" ", " "))
            except Exception:
                pass
        return text

    @staticmethod
    def _remove_emoji(text: str) -> str:
        return re.sub(r'[^\x00-\x7F]+', '', text)

    @staticmethod
    def _expand_slang(text: str) -> str:
        words = text.split()
        return " ".join(SLANG_DICT.get(w, w) for w in words)

    @staticmethod
    def _remove_punctuation(text: str) -> str:
        # Keep apostrophes in contractions temporarily
        text = re.sub(r"[^\w\s']", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _tokenize(self, text: str) -> list:
        if NLTK_AVAILABLE:
            try:
                return word_tokenize(text)
            except Exception:
                pass
        return text.split()

    def _remove_stopwords(self, tokens: list) -> list:
        return [t for t in tokens if t not in self.stop_words and len(t) > 1]

    def _lemmatize(self, tokens: list) -> list:
        if self.lemmatizer:
            try:
                return [self.lemmatizer.lemmatize(t) for t in tokens]
            except Exception:
                pass
        return tokens
