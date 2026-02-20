from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

TOKEN_PATTERN = re.compile(r"[a-z0-9']+")

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but",
    "by", "can", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just",
    "me", "more", "most", "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only",
    "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "with", "would", "you", "your", "yours", "yourself", "yourselves",
}


@dataclass(slots=True)
class CorpusDocument:
    filename: str
    text: str


@dataclass(slots=True)
class SimilarityResult:
    filename: str
    score: float


def tokenize(text: str) -> list[str]:
    tokens = TOKEN_PATTERN.findall(text.lower())
    return [tok for tok in tokens if tok not in STOPWORDS and len(tok) > 1]


def make_excerpt(text: str, max_chars: int) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return normalized
    truncated = normalized[:max_chars].rstrip()
    last_space = truncated.rfind(" ")
    if last_space > int(max_chars * 0.7):
        truncated = truncated[:last_space]
    return truncated + "..."


def _build_tfidf_vectors(query_tokens: list[str], docs_tokens: list[list[str]]) -> tuple[np.ndarray, list[np.ndarray]]:
    vocabulary: dict[str, int] = {}
    for token in query_tokens:
        if token not in vocabulary:
            vocabulary[token] = len(vocabulary)
    for tokens in docs_tokens:
        for token in tokens:
            if token not in vocabulary:
                vocabulary[token] = len(vocabulary)

    if not vocabulary:
        return np.zeros(0, dtype=float), [np.zeros(0, dtype=float) for _ in docs_tokens]

    vocab_size = len(vocabulary)
    n_docs = len(docs_tokens) + 1  # include query

    doc_freq = np.zeros(vocab_size, dtype=float)
    for tokens in [query_tokens, *docs_tokens]:
        for token in set(tokens):
            doc_freq[vocabulary[token]] += 1.0

    idf = np.log((1.0 + n_docs) / (1.0 + doc_freq)) + 1.0

    def tfidf(tokens: list[str]) -> np.ndarray:
        vector = np.zeros(vocab_size, dtype=float)
        if not tokens:
            return vector
        counts = Counter(tokens)
        token_total = float(len(tokens))
        for token, count in counts.items():
            idx = vocabulary[token]
            tf = count / token_total
            vector[idx] = tf * idf[idx]
        return vector

    query_vec = tfidf(query_tokens)
    doc_vecs = [tfidf(tokens) for tokens in docs_tokens]
    return query_vec, doc_vecs


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if math.isclose(denom, 0.0):
        return 0.0
    return float(np.dot(a, b) / denom)


def rank_similar_documents(query_text: str, docs: list[CorpusDocument], top_k: int = 3) -> list[SimilarityResult]:
    if not docs:
        return []

    query_tokens = tokenize(query_text)
    docs_tokens = [tokenize(doc.text) for doc in docs]
    query_vec, doc_vecs = _build_tfidf_vectors(query_tokens, docs_tokens)

    scored: list[SimilarityResult] = []
    for idx, doc in enumerate(docs):
        score = _cosine_similarity(query_vec, doc_vecs[idx])
        scored.append(SimilarityResult(filename=doc.filename, score=score))

    scored.sort(key=lambda item: (-item.score, item.filename))
    return scored[: max(1, top_k)]
