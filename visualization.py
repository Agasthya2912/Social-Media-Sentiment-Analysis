"""
visualization.py — Chart & Graph Generation
============================================
All Plotly-based charts:
  • Pie / Donut — sentiment distribution
  • Bar — sentiment counts
  • Line — sentiment trend over time
  • Scatter — confidence distribution
  • Bar — emotion breakdown
  • Pseudo word-cloud using Plotly
"""

import re
from collections import Counter

try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False


SENTIMENT_COLORS = {
    "Positive": "#28a745",
    "Negative": "#dc3545",
    "Neutral":  "#ffc107",
}

EMOTION_COLORS = {
    "joy":      "#f7b731",
    "anger":    "#e74c3c",
    "sadness":  "#3498db",
    "fear":     "#9b59b6",
    "surprise": "#1abc9c",
    "disgust":  "#e67e22",
    "neutral":  "#95a5a6",
}


class Visualizer:

    def sentiment_pie(self, df) -> "go.Figure | None":
        if not PLOTLY_AVAILABLE:
            return None
        counts = df["Sentiment"].value_counts()
        fig = go.Figure(go.Pie(
            labels=counts.index.tolist(),
            values=counts.values.tolist(),
            hole=0.45,
            marker=dict(colors=[SENTIMENT_COLORS.get(l, "#888") for l in counts.index]),
            textinfo="label+percent",
            textfont_size=13,
        ))
        fig.update_layout(
            title="Sentiment Distribution",
            showlegend=True,
            margin=dict(t=50, b=20, l=10, r=10),
            height=320,
        )
        return fig

    def sentiment_bar(self, df) -> "go.Figure | None":
        if not PLOTLY_AVAILABLE:
            return None
        counts = df["Sentiment"].value_counts().reset_index()
        counts.columns = ["Sentiment", "Count"]
        fig = px.bar(
            counts, x="Sentiment", y="Count",
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            title="Sentiment Count",
            text="Count",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            showlegend=False,
            margin=dict(t=50, b=20, l=10, r=10),
            height=320,
            xaxis_title="", yaxis_title="Number of Comments",
        )
        return fig

    def sentiment_trend(self, df) -> "go.Figure | None":
        if not PLOTLY_AVAILABLE or "Timestamp" not in df.columns:
            return None
        try:
            import pandas as pd
            sub = df.dropna(subset=["Timestamp"]).copy()
            sub["Date"] = pd.to_datetime(sub["Timestamp"]).dt.date
            grp = sub.groupby(["Date", "Sentiment"]).size().reset_index(name="Count")
            fig = px.line(
                grp, x="Date", y="Count", color="Sentiment",
                color_discrete_map=SENTIMENT_COLORS,
                title="Sentiment Over Time",
                markers=True,
            )
            fig.update_layout(
                margin=dict(t=50, b=20, l=10, r=10),
                height=350,
                xaxis_title="Date", yaxis_title="Comment Count",
            )
            return fig
        except Exception:
            return None

    def emotion_chart(self, df) -> "go.Figure | None":
        if not PLOTLY_AVAILABLE or "Emotion" not in df.columns:
            return None
        counts = df["Emotion"].value_counts().reset_index()
        counts.columns = ["Emotion", "Count"]
        fig = px.bar(
            counts, x="Count", y="Emotion", orientation="h",
            color="Emotion",
            color_discrete_map=EMOTION_COLORS,
            title="Emotion Breakdown",
            text="Count",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            showlegend=False,
            margin=dict(t=50, b=20, l=10, r=10),
            height=320,
            xaxis_title="Count", yaxis_title="",
        )
        return fig

    def confidence_distribution(self, df) -> "go.Figure | None":
        if not PLOTLY_AVAILABLE or "Confidence" not in df.columns:
            return None
        fig = px.histogram(
            df, x="Confidence", color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            nbins=20, barmode="overlay",
            title="Confidence Score Distribution",
            opacity=0.7,
        )
        fig.update_layout(
            margin=dict(t=50, b=20, l=10, r=10),
            height=300,
            xaxis_title="Confidence", yaxis_title="Count",
        )
        return fig

    def wordcloud_chart(self, df, sentiment_filter: str = "All") -> "go.Figure | None":
        """Fake word cloud using a scatter plot with sized text (Plotly-native)."""
        if not PLOTLY_AVAILABLE:
            return None
        try:
            import random, math
            import pandas as pd

            if sentiment_filter != "All" and "Sentiment" in df.columns:
                sub = df[df["Sentiment"] == sentiment_filter]
            else:
                sub = df

            stop = {"the","a","an","is","it","to","and","in","of","i","this","that",
                    "for","was","are","on","with","be","have","my","you","me","we",
                    "not","so","but","they","at","from","do","by","or","what","your",
                    "just","its","im","dont","cant","very","really","so","get","got"}

            words = []
            for text in sub["Comment"].dropna():
                words += [w.lower() for w in re.findall(r"\b[a-zA-Z]{3,}\b", str(text))
                          if w.lower() not in stop]

            if not words:
                return None

            freq = Counter(words).most_common(40)
            max_freq = freq[0][1] if freq else 1

            random.seed(42)
            x_vals, y_vals, sizes, texts, hovers = [], [], [], [], []
            for word, count in freq:
                x_vals.append(random.uniform(0, 10))
                y_vals.append(random.uniform(0, 10))
                sizes.append(12 + int(count / max_freq * 40))
                texts.append(word)
                hovers.append(f"{word}: {count}")

            color = {"Positive": "#28a745", "Negative": "#dc3545",
                     "Neutral": "#ffc107", "All": "#667eea"}.get(sentiment_filter, "#667eea")

            fig = go.Figure()
            for x, y, size, text, hover in zip(x_vals, y_vals, sizes, texts, hovers):
                fig.add_trace(go.Scatter(
                    x=[x], y=[y], mode="text",
                    text=[text],
                    textfont=dict(size=size, color=color),
                    hovertext=[hover], hoverinfo="text",
                    showlegend=False,
                ))

            fig.update_layout(
                title=f"Word Cloud — {sentiment_filter}",
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                margin=dict(t=50, b=10, l=10, r=10),
                height=280,
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            return fig
        except Exception:
            return None

    def score_gauge(self, score: float) -> "go.Figure | None":
        """Gauge chart for overall sentiment score (−1 to +1)."""
        if not PLOTLY_AVAILABLE:
            return None
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Overall Sentiment Score"},
            gauge={
                "axis": {"range": [-1, 1]},
                "bar":  {"color": "#667eea"},
                "steps": [
                    {"range": [-1, -0.05], "color": "#f8d7da"},
                    {"range": [-0.05, 0.05], "color": "#fff3cd"},
                    {"range": [0.05, 1],    "color": "#d4edda"},
                ],
                "threshold": {
                    "line": {"color": "black", "width": 2},
                    "thickness": 0.75,
                    "value": score,
                },
            },
            number={"suffix": "", "valueformat": ".3f"},
        ))
        fig.update_layout(height=250, margin=dict(t=60, b=10, l=10, r=10))
        return fig
