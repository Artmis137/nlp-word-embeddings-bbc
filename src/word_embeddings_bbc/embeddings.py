"""Modèles d'embeddings : chargement, entraînement et requêtes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from gensim.models import FastText, Word2Vec
from gensim.models.keyedvectors import KeyedVectors

from .config import PRETRAINED_MODEL, RANDOM_STATE

# Hyperparamètres communs : skip-gram, 300 dimensions, fenêtre 5.
# `workers=1` + graine fixe : résultats reproductibles d'une exécution à l'autre.
SKIPGRAM_PARAMS: dict[str, Any] = {
    "vector_size": 300,
    "window": 5,
    "min_count": 2,
    "sg": 1,
    "negative": 10,
    "epochs": 20,
    "workers": 1,
    "seed": RANDOM_STATE,
}


def load_pretrained(name: str = PRETRAINED_MODEL) -> KeyedVectors:
    """Charge un modèle gensim-data (téléchargé une fois, puis mis en cache)."""
    import gensim.downloader as api

    return api.load(name)


def train_word2vec(documents: Sequence[Sequence[str]], **overrides: Any) -> Word2Vec:
    """Word2Vec skip-gram : un vecteur par mot du vocabulaire."""
    params = {**SKIPGRAM_PARAMS, **overrides}
    return Word2Vec(sentences=[list(doc) for doc in documents], **params)


def train_fasttext(documents: Sequence[Sequence[str]], **overrides: Any) -> FastText:
    """fastText skip-gram : vecteur d'un mot = somme de ses n-grammes (3 à 6)."""
    params = {**SKIPGRAM_PARAMS, "min_n": 3, "max_n": 6, **overrides}
    return FastText(sentences=[list(doc) for doc in documents], **params)


def lookup_vectors(
    keyed: KeyedVectors, words: Sequence[str]
) -> tuple[np.ndarray, list[str], list[str]]:
    """Aligne une liste de mots sur une table de vecteurs.

    Returns:
        Matrice (n, d) des mots trouvés, mots trouvés, mots absents.
    """
    found, missing, vectors = [], [], []
    for word in words:
        if word in keyed:
            found.append(word)
            vectors.append(np.asarray(keyed[word], dtype=float))
        else:
            missing.append(word)
    matrix = np.vstack(vectors) if vectors else np.empty((0, keyed.vector_size))
    return matrix, found, missing


def document_matrix(documents: Sequence[Sequence[str]], keyed: KeyedVectors) -> np.ndarray:
    """Un article = moyenne des vecteurs de ses tokens (zéros si aucun n'est connu)."""
    rows = []
    for tokens in documents:
        present = [np.asarray(keyed[t], dtype=float) for t in tokens if t in keyed]
        rows.append(np.mean(present, axis=0) if present else np.zeros(keyed.vector_size))
    return np.vstack(rows)


def vector_analogy(
    keyed: KeyedVectors, minus: str, start: str, added: str, k: int = 8
) -> list[tuple[str, float]]:
    """Voisins de `start - minus + added` (les trois mots de la formule sont exclus)."""
    if not all(word in keyed for word in (minus, start, added)):
        return []
    return keyed.most_similar(positive=[start, added], negative=[minus], topn=k)


def nearest_words(keyed: KeyedVectors, word: str, k: int = 6) -> list[str] | None:
    """k plus proches voisins au cosinus, ou None si le modèle n'a pas de vecteur."""
    try:
        return [name for name, _score in keyed.most_similar(word, topn=k)]
    except KeyError:
        return None
