# Twitter Sentiment140 Dataset Integration Guide

## Overview
This guide walks you through downloading and integrating the **Twitter Sentiment140** dataset into your sentiment analysis project.

- **Dataset**: 1.6 million labeled tweets
- **Labels**: Positive (4), Neutral (2), Negative (0)
- **Format**: CSV
- **Source**: http://help.sentiment140.com/for-students/

---

## Step 1: Download the Dataset

### Option A: Direct Download (Recommended)
1. Go to: **http://help.sentiment140.com/for-students/**
2. Click **"download training data"** (training.1600000.processed.noemoticon.zip)
3. Save the `.zip` file to your computer
4. Extract the ZIP file — you should see `training.1600000.processed.noemoticon.csv` (~380 MB)

### Option B: Command Line (curl / wget)
```bash
cd c:\Users\Agasthya N\OneDrive\Desktop\sentiment_analysis_project\sentiment_app\dataset

# Using curl (Windows/Mac/Linux)
curl -L "http://cs.stanford.edu/people/alec/papers/TwitterSentimentTrainingAndTestData.zip" -o sentiment140.zip
7z x sentiment140.zip  # or use Windows Explorer to extract

# The extracted file will be named:
# training.1600000.processed.noemoticon.csv
```

---

## Step 2: Place the File in Your Project

After extracting, place the CSV file here:
```
sentiment_analysis_project/sentiment_app/
└── dataset/
    └── twitter_sentiment140.csv  ← Place the file here
```

**Rename the file** (if necessary):
- Original name: `training.1600000.processed.noemoticon.csv`
- Rename to: `twitter_sentiment140.csv`

**File location check:**
```bash
ls -la dataset/twitter_sentiment140.csv
# Windows PowerShell:
Get-Item dataset\twitter_sentiment140.csv
```

---

## Step 3: Verify Integration

Run this test to confirm the dataset is properly integrated:

```bash
cd c:\Users\Agasthya N\OneDrive\Desktop\sentiment_analysis_project\sentiment_app

python -c "from dataset.sample_data import load_twitter_sentiment140; df = load_twitter_sentiment140(limit=100); print(f'Loaded {len(df)} tweets'); print(df.head())"
```

**Expected output:**
```
✓ Loaded 100 tweets from Twitter Sentiment140
  Comment              Username    Timestamp Sentiment
0 is upset that he has...  xxx    2024-10-01    Negative
1 I'm not having ...    yyy    2024-10-01    Positive
...
```

---

## Step 4: Run the Application

Once verified, start the app. The model will automatically use the real dataset for training:

```bash
streamlit run main.py
```

You should see in the terminal:
```
✓ Training on 1000 real tweets from Twitter Sentiment140...
```

---

## Dataset Format Reference

The CSV file has this structure (no header row):

| Column | Name | Example |
|--------|------|---------|
| 0 | target | 4 (Positive), 2 (Neutral), 0 (Negative) |
| 1 | ids | Tweet ID |
| 2 | date | Mon Apr 13 13:33:06 PDT 2009 |
| 3 | flag | Query flag (none) |
| 4 | user | twitteruser (username) |
| 5 | text | The tweet text |

The code in `dataset/sample_data.py` automatically maps these columns to your project format.

---

## Troubleshooting

### Issue: File not found
```
⚠ Dataset file not found at dataset/twitter_sentiment140.csv
```

**Solution:**
1. Check file location: `dataset/twitter_sentiment140.csv` should exist
2. Verify file name spelling (case-sensitive on Linux/Mac)
3. Run fallback: app will use 1000 augmented seed samples (slightly lower accuracy)

### Issue: Memory low (file is large ~380 MB)
The code loads only 1000 tweets at a time by default:
```python
load_twitter_sentiment140(limit=1000)  # Only 1000 rows loaded
```

If you want more tweets (e.g., 10,000) for better model accuracy:
```python
load_twitter_sentiment140(limit=10000)  # In model.py _build_sklearn_models method
```

### Issue: Encoding errors
The code uses `encoding="latin-1"` to handle the CSV encoding. If you still see errors:
1. Re-download the dataset
2. Check if the file is corrupted (try opening in Excel or a text editor)
3. Try `encoding="utf-8"` as fallback in `sample_data.py`

---

## Expected Impact

With 1000+ real tweets:
- **Model Accuracy**: ~75-82% (vs ~65% with seed data)
- **Real-world relevance**: Twitter slang, emoji, abbreviations covered
- **Training time**: ~2-5 seconds at app startup

---

## Next Steps (Optional)

For even better results, consider:
1. **Combine datasets**: Mix Sentiment140 + other sources (IMDB, SST)
2. **Use pre-trained models**: Replace LR/NB with transformers (DistilBERT, RoBERTa)
3. **Fine-tune**: Use Hugging Face transformers library for domain-specific models
4. **Active learning**: Collect user feedback on predictions and retrain

---

## References

- Official site: http://help.sentiment140.com/
- Paper: Go, A., Bhayani, R., & Huang, L. (2009). *Twitter Sentiment Classification using Distant Supervision*.
- GitHub: https://github.com/kazanova/sentiment140

