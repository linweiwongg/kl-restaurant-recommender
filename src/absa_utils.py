import re, json
import pandas as pd

def load_aspects(path):
    with open(path) as f:
        return json.load(f)

def split_sentences(text):
    """Split on . ! ? including when the next sentence has no space (e.g. 'great.The')."""
    text = re.sub(r'\s+', ' ', str(text)).strip()
    parts = re.split(r'(?<=[.!?])\s+|(?<=[.!?])(?=[A-Z])', text)
    return [p.strip() for p in parts if len(p.strip()) > 2]

def build_patterns(aspects):
    return {a: re.compile(r'\b(' + '|'.join(words) + r')\b', re.IGNORECASE) for a, words in aspects.items()}

def find_aspect_sentences(df, id_col, text_col, patterns):
    """One row per (review, sentence, aspect) where the sentence mentions the aspect."""
    rows = []
    for rid, text in zip(df[id_col], df[text_col]):
        for i, s in enumerate(split_sentences(text)):
            for a, p in patterns.items():
                m = p.search(s)
                if m:
                    rows.append({'review_id': rid, 'sent_no': i, 'sentence': s,
                                 'aspect': a, 'term': m.group(0).lower()})
    return pd.DataFrame(rows)

# ---------- Approach A: VADER ----------
_sia = None
def vader_scores(sentences):
    global _sia
    if _sia is None:
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        _sia = SentimentIntensityAnalyzer()
    return [_sia.polarity_scores(s)['compound'] for s in sentences]

def vader_label(score):
    return 'positive' if score >= 0.05 else ('negative' if score <= -0.05 else 'neutral')

# ---------- Approach B: pre-trained ABSA model ----------
_clf = None
MODEL_NAME = 'yangheng/deberta-v3-base-absa-v1.1'

def absa_scores(sentences, terms, batch_size=32):
    """Returns (score = P(positive) - P(negative), predicted label) for each (sentence, aspect term)."""
    global _clf
    if _clf is None:
        import torch
        from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
        tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
        tok.model_max_length = 512
        mdl = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        _clf = pipeline('text-classification', model=mdl, tokenizer=tok,
                        device=0 if torch.cuda.is_available() else -1)
    inputs = [{'text': s, 'text_pair': t} for s, t in zip(sentences, terms)]
    out = _clf(inputs, top_k=None, batch_size=batch_size, truncation=True)
    scores, labels = [], []
    for o in out:
        p = {d['label'].lower(): d['score'] for d in o}
        scores.append(p.get('positive', 0) - p.get('negative', 0))
        labels.append(max(p, key=p.get))
    return scores, labels

# ---------- Combine sentence scores ----------
def review_level(pairs, score_col):
    """Average sentence scores into one score per review and aspect."""
    return pairs.groupby(['review_id', 'aspect'])[score_col].mean().unstack()
