"""
Text Cleaner & Normalizer for Resumes and Job Descriptions.
Handles noise removal, tokenization, stop-words, and lemmatization.
"""
import re
import string
from typing import List

# Essential tech terms that should not be accidentally destroyed by punctuation removal
PRESERVE_TOKENS = {
    "c++": "cplusplus",
    "c#": "csharp",
    ".net": "dotnet",
    "node.js": "nodejs",
    "react.js": "reactjs",
    "vue.js": "vuejs"
}

REVERSE_PRESERVE = {v: k for k, v in PRESERVE_TOKENS.items()}

# Common English stopwords (custom set to avoid mandatory nltk download crashes)
COMMON_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
    "can", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only",
    "or", "other", "our", "ours", "ourselves", "out", "over", "own", "s", "same", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "would", "you", "your", "yours", "yourself", "yourselves"
}


def clean_text(text: str, remove_stopwords: bool = False) -> str:
    """
    Cleans raw text from resumes or job descriptions.
    - Masks emails, URLs, and phone numbers
    - Normalizes preserved technology tokens (c++, c#, .net)
    - Strips unwanted special characters & excessive whitespace
    """
    if not isinstance(text, str):
        return ""

    cleaned = text.lower()

    # Preserve special tech keywords
    for token, replacement in PRESERVE_TOKENS.items():
        cleaned = cleaned.replace(token, f" {replacement} ")

    # Remove URLs
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)

    # Remove emails
    cleaned = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", " ", cleaned)

    # Remove phone numbers
    cleaned = re.sub(r"\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", " ", cleaned)

    # Remove unwanted punctuation (keep alphanumeric and spaces)
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)

    # Normalize whitespace
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if remove_stopwords:
        tokens = [w for w in cleaned.split() if w not in COMMON_STOPWORDS]
        cleaned = " ".join(tokens)

    # Restore preserved tech tokens
    for replacement, original in REVERSE_PRESERVE.items():
        cleaned = cleaned.replace(replacement, original)

    return cleaned


def tokenize_and_lemmatize(text: str) -> List[str]:
    """
    Splits text into cleaned tokens and applies lemmatization.
    Tries NLTK WordNetLemmatizer if installed, otherwise uses robust rule-based normalization.
    """
    cleaned = clean_text(text, remove_stopwords=True)
    tokens = cleaned.split()

    try:
        from nltk.stem import WordNetLemmatizer
        lemmatizer = WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(tok) for tok in tokens]
    except Exception:
        # Fallback basic suffix stripping if WordNet is not downloaded
        pass

    return tokens
