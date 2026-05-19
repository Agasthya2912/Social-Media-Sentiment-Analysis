"""
analysis.py — Bulk Comment Analyzer
=====================================
Orchestrates the analysis of entire DataFrames.
Handles progress reporting, result aggregation.
"""

import pandas as pd
import re
from collections import Counter


class BulkAnalyzer:
    """Runs sentiment model over a DataFrame of comments."""

    def __init__(self, model, preprocessor):
        self.model        = model
        self.preprocessor = preprocessor

    def analyze_bulk(self, df: pd.DataFrame, model_choice: str,
                     progress_callback=None) -> pd.DataFrame:
        """
        Analyze all comments in df["Comment"] column.
        Returns enriched DataFrame with prediction columns.
        """
        if "Comment" not in df.columns:
            # Try to find a suitable column
            text_cols = [c for c in df.columns if df[c].dtype == object]
            if text_cols:
                df = df.rename(columns={text_cols[0]: "Comment"})
            else:
                raise ValueError("No text column found in the uploaded file.")

        results = []
        total   = len(df)

        for i, row in enumerate(df.itertuples(), 1):
            comment = str(getattr(row, "Comment", "") or "")
            if not comment.strip():
                results.append(self._empty_result(comment))
            else:
                try:
                    r = self.model.predict_single(comment, model_choice)
                    results.append(r)
                except Exception as e:
                    results.append(self._empty_result(comment))

            if progress_callback:
                try:
                    progress_callback(i, total)
                except Exception:
                    pass

        # Build results DataFrame
        result_df = pd.DataFrame(results)
        result_df.insert(0, "Comment", df["Comment"].values[:len(result_df)])

        # Carry over optional columns
        for col in ["Username", "Timestamp"]:
            if col in df.columns:
                result_df[col] = df[col].values[:len(result_df)]

        # Rename for display
        rename_map = {
            "sentiment":  "Sentiment",
            "confidence": "Confidence",
            "score":      "Score",
            "emotion":    "Emotion",
            "sarcasm":    "Sarcasm",
            "toxic":      "Toxic",
            "spam":       "Spam",
            "language":   "Language",
        }
        result_df = result_df.rename(columns={k: v for k, v in rename_map.items() if k in result_df.columns})

        # Parse timestamp if available
        if "Timestamp" in result_df.columns:
            result_df["Timestamp"] = pd.to_datetime(result_df["Timestamp"], errors="coerce")

        return result_df

    @staticmethod
    def _empty_result(comment: str) -> dict:
        return {
            "sentiment":  "Neutral",
            "confidence": 0.5,
            "score":      0.0,
            "emotion":    "neutral",
            "sarcasm":    False,
            "toxic":      False,
            "spam":       False,
            "language":   "en",
            "positive_keywords": [],
            "negative_keywords": [],
            "all_scores": {"Positive": 0.33, "Negative": 0.33, "Neutral": 0.34},
            "explanation": "Empty or invalid comment.",
        }

    @staticmethod
    def get_keyword_frequencies(df: pd.DataFrame, sentiment_filter: str = None) -> Counter:
        """Extract word frequencies from a results DataFrame."""
        if sentiment_filter and "Sentiment" in df.columns:
            sub = df[df["Sentiment"] == sentiment_filter]
        else:
            sub = df

        if "Comment" not in sub.columns:
            return Counter()

        all_words = []
        stop = {"the", "a", "an", "is", "it", "to", "and", "in", "of", "i",
                "this", "that", "for", "was", "are", "on", "with", "be",
                "have", "my", "you", "me", "we", "not", "so", "but", "they",
                "at", "from", "do", "by", "or", "what", "your", "just"}
        for text in sub["Comment"].dropna():
            words = re.findall(r"\b[a-zA-Z]{3,}\b", str(text).lower())
            all_words.extend([w for w in words if w not in stop])
        return Counter(all_words)
