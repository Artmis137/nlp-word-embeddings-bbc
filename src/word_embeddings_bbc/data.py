"""Chargement du corpus BBC, tokenisation et mots-clés par rubrique."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.model_selection import train_test_split

from .config import BBC_URL, RANDOM_STATE

TOKEN_RE = re.compile(r"[a-z]{2,}")
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS)

# Mots très fréquents dans la presse qui ne caractérisent aucune rubrique.
EXTRA_STOP_WORDS = frozenset(
    # fmt: off
    {
        "mr",
        "mrs",
        "said",
        "year",
        "years",
        "people",
        "new",
        "uk",
        "bn",
        "also",
        "would",
        "could",
        "one",
        "two",
        "first",
        "last",
        "time",
        "told",
        "added",
        "just",
        "like",
        "get",
    }
    # fmt: on
)


def load_bbc(source: str = BBC_URL) -> pd.DataFrame:
    """Charge BBC News et ajoute `topic_id` (code entier de la rubrique)."""
    df = pd.read_csv(source)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    if "topic_id" not in df.columns:
        df["topic_id"] = df["topic"].astype("category").cat.codes
    return df


def tokenize(text: str) -> list[str]:
    """Coupe un texte en mots minuscules (≥ 2 lettres), sans stopwords."""
    tokens = TOKEN_RE.findall(str(text).lower())
    return [token for token in tokens if token not in STOP_WORDS]


def top_terms_per_topic(
    df: pd.DataFrame,
    text_column: str = "text",
    topic_column: str = "topic",
    top_n: int = 20,
    min_df: int = 5,
) -> dict[str, list[str]]:
    """Termes qui distinguent une rubrique des autres.

    Score d'un terme = TF-IDF moyen dans la rubrique − TF-IDF moyen hors rubrique.
    """
    vectorizer = TfidfVectorizer(
        stop_words=sorted(STOP_WORDS | EXTRA_STOP_WORDS),
        min_df=min_df,
        max_df=0.7,
        token_pattern=r"[a-z]{2,}",
        lowercase=True,
    )
    matrix = vectorizer.fit_transform(df[text_column].astype(str))
    names = vectorizer.get_feature_names_out()
    labels = df[topic_column].to_numpy()
    top_terms: dict[str, list[str]] = {}
    for topic in df[topic_column].unique():
        inside = labels == topic
        mean_in = np.asarray(matrix[inside].mean(axis=0)).ravel()
        mean_out = np.asarray(matrix[~inside].mean(axis=0)).ravel()
        order = (mean_in - mean_out).argsort()[::-1][:top_n]
        top_terms[topic] = names[order].tolist()
    return top_terms


def flatten_keywords(top_terms: dict[str, list[str]]) -> tuple[list[str], list[str]]:
    """Aplatit {rubrique: mots} en deux listes alignées (mots, rubriques)."""
    words: list[str] = []
    topics: list[str] = []
    for topic, terms in top_terms.items():
        words.extend(terms)
        topics.extend([topic] * len(terms))
    return words, topics


def split_train_test(
    df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split stratifié par rubrique, index remis à zéro."""
    train, test = train_test_split(
        df, test_size=test_size, stratify=df["topic"], random_state=random_state
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)
