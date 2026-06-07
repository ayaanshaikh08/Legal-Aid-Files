import re
from typing import Dict, List

import nltk

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

from nltk import sent_tokenize as nltk_sent_tokenize
from nltk import word_tokenize as nltk_word_tokenize

TOKEN_CHAR_RATIO: float = 4.0


def split_sentences(text: str) -> List[str]:
    if not text:
        return []
    sentences = nltk_sent_tokenize(text)
    return [s.strip() for s in sentences if s.strip()]


def tokenize_words(text: str) -> List[str]:
    if not text:
        return []
    tokens = nltk_word_tokenize(text)
    return tokens


def count_tokens(text: str) -> int:
    if not text:
        return 0
    words = len(tokenize_words(text))
    return max(words, round(len(text) / TOKEN_CHAR_RATIO))


def count_characters(text: str) -> int:
    if not text:
        return 0
    return len(text)


def text_statistics(text: str) -> Dict[str, int]:
    if not text or not text.strip():
        return {
            "characters": 0,
            "words": 0,
            "sentences": 0,
            "tokens": 0,
        }

    characters = len(text)
    words = len(tokenize_words(text))
    sentences = len(split_sentences(text))
    tokens = count_tokens(text)

    return {
        "characters": characters,
        "words": words,
        "sentences": sentences,
        "tokens": tokens,
    }
