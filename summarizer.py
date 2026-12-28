"""Core NLP logic: file reading, extractive (TextRank) and abstractive (BART)."""
import re
import threading
from functools import lru_cache
from pathlib import Path

import networkx as nx
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from reader import clean, extract_text

# Download NLTK data only when missing, so the app starts offline.
for pkg, path in (("punkt_tab", "tokenizers/punkt_tab"),
                  ("stopwords", "corpora/stopwords"),
                  ("wordnet", "corpora/wordnet")):
    try:
        nltk.data.find(path)
    except LookupError:
        try:
            nltk.data.find(path + ".zip")
        except LookupError:
            nltk.download(pkg, quiet=True)

MODEL_NAME = "sshleifer/distilbart-cnn-12-6"  # or "facebook/bart-large-cnn"
MODEL_DIR = Path(__file__).parent / "models" / "distilbart"  # made by setup_offline.py
ABSTRACT_LOCK = threading.Lock()  # one rewrite job at a time
MAX_CHARS = 500_000
RATIOS = {"short": 0.15, "medium": 0.30, "detailed": 0.50}
POINTS = {"short": 3, "medium": 5, "detailed": 8}
LENGTHS = {"short": (20, 60), "medium": (50, 130), "detailed": (90, 220)}


def preprocess(sentence):
    """Tokenize, remove stop words, lemmatize."""
    stop = set(stopwords.words("english"))
    lemma = WordNetLemmatizer()
    words = word_tokenize(sentence.lower())
    return " ".join(lemma.lemmatize(w) for w in words if w.isalnum() and w not in stop)


CUES = r"\b(important|significant|key|main|result|therefore|however|conclusion|finally|must|goal|found|shows?)\b"
FACTS = r"\d|\b(percent|million|billion|thousand|January|February|March|April|June|July|August|September|October|November|December)\b"


def rank(sentences):
    """Score = TextRank 50% + keyword weight 25% + position 15% + cue words or numbers 10%."""
    try:
        matrix = TfidfVectorizer().fit_transform([preprocess(s) for s in sentences])
    except ValueError:  # no usable words
        raise ValueError("Text has no meaningful English words.")
    similarity = cosine_similarity(matrix)
    np.fill_diagonal(similarity, 0)
    ranks = nx.pagerank(nx.from_numpy_array(similarity))
    graph = np.array([ranks[i] for i in range(len(sentences))])
    weight = matrix.sum(axis=1).A1
    position = np.array([1 / (1 + 0.2 * i) for i in range(len(sentences))])
    cue = np.array([1.0 if re.search(CUES, s, re.I) or re.search(r"\d", s) else 0.0 for s in sentences])
    score = (0.5 * graph / graph.max() + 0.25 * weight / (weight.max() or 1)
             + 0.15 * position + 0.1 * cue)
    return score, similarity


def pick(sentences, count, allowed=None):
    """MMR: prefer high scores but avoid sentences that repeat one already chosen."""
    score, similarity = rank(sentences)
    left = list(range(len(sentences)) if allowed is None else allowed)
    chosen = []
    while left and len(chosen) < count:
        best = max(left, key=lambda i: 0.7 * score[i] - 0.3 * max((similarity[i][j] for j in chosen), default=0))
        left.remove(best)
        if all(similarity[best][j] < 0.85 for j in chosen):
            chosen.append(best)
    return [sentences[i] for i in sorted(chosen)]


def extractive(text, length="medium"):
    sentences = sent_tokenize(text)
    if len(sentences) <= 2:
        return text
    return " ".join(pick(sentences, max(1, round(len(sentences) * RATIOS[length]))))


def points(text, length="medium"):
    """The most important ideas, one per line."""
    return "\n".join("• " + s for s in pick(sent_tokenize(text), POINTS[length]))


def facts(text, length="medium"):
    """Important sentences that contain numbers, dates or amounts."""
    sentences = sent_tokenize(text)
    found = [i for i, s in enumerate(sentences) if re.search(FACTS, s)]
    if not found:
        raise ValueError("No numbers or dates were found in this text.")
    return "\n".join("• " + s for s in pick(sentences, POINTS[length] * 2, found))


@lru_cache(maxsize=1)
def load_model():
    """Load the transformer once (first run downloads it)."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    source = MODEL_DIR if MODEL_DIR.exists() else MODEL_NAME
    try:
        tokenizer = AutoTokenizer.from_pretrained(source)
        model = AutoModelForSeq2SeqLM.from_pretrained(source).eval()
    except OSError:
        raise ValueError("The rewrite model is not installed. Run setup_offline.py once with internet.")
    return tokenizer, model


def chunk(text, tokenizer, limit=900):
    """Split long text on sentence boundaries to fit the model's input."""
    chunks, current, size = [], [], 0
    for sentence in sent_tokenize(text):
        n = len(tokenizer.encode(sentence, add_special_tokens=False))
        if current and size + n > limit:
            chunks.append(" ".join(current))
            current, size = [], 0
        current.append(sentence)
        size += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def abstractive(text, length="medium"):
    """Generate new sentences with DistilBART."""
    import torch
    tokenizer, model = load_model()
    low, high = LENGTHS[length]
    parts = chunk(text, tokenizer)
    results = []
    for part in parts:
        inputs = tokenizer(part, return_tensors="pt", truncation=True, max_length=1024)
        size = inputs["input_ids"].shape[1]
        # Never ask for a summary longer than the input itself.
        max_len = max(20, min(high, int(size * 0.8)))
        with torch.no_grad():
            ids = model.generate(**inputs, max_length=max_len,
                                 min_length=min(low, max_len // 2),
                                 num_beams=4, no_repeat_ngram_size=3,
                                 early_stopping=True)
        results.append(tokenizer.decode(ids[0], skip_special_tokens=True).strip())
    return " ".join(results)


def keywords(text, top=6):
    """Highest total TF-IDF words."""
    docs = [preprocess(s) for s in sent_tokenize(text)]
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b[^\W\d_]{3,}\b")
    try:
        totals = vectorizer.fit_transform(docs).sum(axis=0).A1
    except ValueError:
        return []
    words = vectorizer.get_feature_names_out()
    return [str(words[i]) for i in totals.argsort()[::-1][:top]]


def summarize(text, mode="extractive", length="medium", style="paragraph"):
    if len(text) > MAX_CHARS:
        raise ValueError("Text is too long. The limit is 500,000 characters.")
    text = clean(text)
    if len(text.split()) < 30:
        raise ValueError("Please enter at least 30 words.")
    if length not in RATIOS:
        length = "medium"
    total = len(text.split())
    # Very long documents: keep the strongest sentences first, for speed.
    limit = 80 if mode == "abstractive" else 800
    sentences = sent_tokenize(text)
    if len(sentences) > limit:
        text = " ".join(pick(sentences, limit))
    engine = {"abstractive": abstractive, "points": points, "facts": facts}.get(mode, extractive)
    if mode == "abstractive":
        with ABSTRACT_LOCK:
            summary = engine(text, length)
    else:
        summary = engine(text, length)
    original, short = total, len(summary.replace("•", "").split())
    words = keywords(text)
    if style == "bullets" and mode not in ("points", "facts"):
        summary = "\n".join("• " + s for s in sent_tokenize(summary))
    return {"keywords": words, "summary": summary, "original_words": original, "summary_words": short,
            "reduction": round(max(0, 1 - short / original) * 100, 1)}
