import numpy as np
import pytest
from gensim.models.keyedvectors import KeyedVectors

from word_embeddings_bbc.embeddings import (
    document_matrix,
    lookup_vectors,
    nearest_words,
    train_fasttext,
    train_word2vec,
    vector_analogy,
)


@pytest.fixture
def keyed():
    kv = KeyedVectors(vector_size=2)
    kv.add_vectors(
        ["man", "woman", "king", "queen"],
        np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.1], [0.1, 2.0]]),
    )
    return kv


SPORT = ["football"] + [f"sport{i}" for i in range(40)]
TECH = [f"tech{i}" for i in range(40)]


@pytest.fixture(scope="module")
def corpus():
    """Deux « rubriques » synthétiques qui ne partagent aucun mot."""
    rng = np.random.default_rng(0)

    def docs(pool):
        return [[str(w) for w in rng.choice(pool, 10, replace=False)] for _ in range(300)]

    return docs(SPORT) + docs(TECH)


def test_lookup_vectors_splits_found_and_missing(keyed):
    matrix, found, missing = lookup_vectors(keyed, ["king", "rome", "queen"])
    assert matrix.shape == (2, 2)
    assert found == ["king", "queen"]
    assert missing == ["rome"]


def test_document_matrix_averages_known_tokens_and_zero_fills(keyed):
    matrix = document_matrix([["man", "woman", "unknown"], ["unknown"]], keyed)
    np.testing.assert_allclose(matrix, [[0.5, 0.5], [0.0, 0.0]])


def test_vector_analogy(keyed):
    assert vector_analogy(keyed, "man", "king", "woman", k=1)[0][0] == "queen"
    assert vector_analogy(keyed, "man", "paris", "woman") == []


def test_word2vec_learns_topical_neighbours(corpus):
    """Garde-fou : un modèle non entraîné aurait des voisins aléatoires."""
    model = train_word2vec(corpus, vector_size=20, epochs=10, min_count=1)
    assert all(word.startswith("sport") for word in nearest_words(model.wv, "football", k=10))
    assert nearest_words(model.wv, "goverment") is None


def test_fasttext_builds_vectors_for_unseen_words(corpus):
    model = train_fasttext(corpus, vector_size=20, epochs=5, min_count=1)
    assert "footbal" not in model.wv.key_to_index
    assert nearest_words(model.wv, "footbal", k=1) == ["football"]
    assert nearest_words(model.wv, "tech100", k=1)[0].startswith("tech")
