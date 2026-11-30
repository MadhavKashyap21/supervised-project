"""
Semantic Embeddings Module: Sentence-BERT (SBERT) vectorizer with
automatic high-speed TF-IDF fallback for offline or low-resource environments.
"""
import numpy as np
from typing import Optional
from src.config import SBERT_MODEL_NAME
from src.features.similarity_metrics import cosine_similarity_score

# Singleton cache for model
_SBERT_MODEL = None
_TRIED_LOADING_SBERT = False


def _get_sbert_model():
    global _SBERT_MODEL, _TRIED_LOADING_SBERT
    if _TRIED_LOADING_SBERT:
        return _SBERT_MODEL

    _TRIED_LOADING_SBERT = True
    try:
        from sentence_transformers import SentenceTransformer
        _SBERT_MODEL = SentenceTransformer(SBERT_MODEL_NAME)
    except Exception:
        _SBERT_MODEL = None
    return _SBERT_MODEL


def get_text_embedding(text: str) -> np.ndarray:
    """
    Computes dense 384-d semantic embedding using Sentence-BERT.
    Falls back to hashing vectorizer if SBERT is unavailable.
    """
    if not isinstance(text, str) or not text.strip():
        return np.zeros(384, dtype=np.float32)

    model = _get_sbert_model()
    if model is not None:
        try:
            return model.encode(text, show_progress_bar=False, normalize_embeddings=True)
        except Exception:
            pass

    # Fallback pseudo-dense embedding via HashingVectorizer
    from sklearn.feature_extraction.text import HashingVectorizer
    hv = HashingVectorizer(n_features=384, norm="l2")
    sparse_vec = hv.transform([text])
    return sparse_vec.toarray()[0]


def compute_semantic_similarity(text_a: str, text_b: str) -> float:
    """
    Computes semantic similarity between resume text and job description text.
    Returns cosine similarity bounded in [0.0, 1.0].
    """
    if not text_a or not text_b:
        return 0.0

    model = _get_sbert_model()
    if model is not None:
        try:
            vec_a = model.encode(text_a, show_progress_bar=False, normalize_embeddings=True)
            vec_b = model.encode(text_b, show_progress_bar=False, normalize_embeddings=True)
            return cosine_similarity_score(vec_a, vec_b)
        except Exception:
            pass

    # Fallback to TfidfVectorizer
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        tfidf = TfidfVectorizer(max_features=1000, stop_words="english")
        matrix = tfidf.fit_transform([text_a, text_b])
        return cosine_similarity_score(matrix[0].toarray(), matrix[1].toarray())
    except Exception:
        # Simple word token overlap fallback
        set_a = set(text_a.lower().split())
        set_b = set(text_b.lower().split())
        if not set_a or not set_b:
            return 0.0
        return float(len(set_a.intersection(set_b)) / (len(set_a.union(set_b)) + 1e-5))
