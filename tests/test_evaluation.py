import numpy as np

from word_embeddings_bbc.evaluation import apply_kmeans, classify_documents, synchronize_labels


def test_synchronize_labels_recovers_permutation():
    true = [0, 0, 1, 1, 2, 2]
    clusters = [2, 2, 0, 0, 1, 1]
    assert synchronize_labels(true, clusters) == true


def test_kmeans_separates_obvious_clusters():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(0, 0.1, (20, 2)), rng.normal(5, 0.1, (20, 2))])
    true = [0] * 20 + [1] * 20
    labels = apply_kmeans(x, n_clusters=2, n_init=5)
    assert synchronize_labels(true, labels.tolist()) == true


def test_classify_documents_scores():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(0, 0.1, (30, 3)), rng.normal(3, 0.1, (30, 3))])
    y = ["a"] * 30 + ["b"] * 30
    result = classify_documents("toy", x[::2], y[::2], x[1::2], y[1::2])
    assert result.accuracy == 1.0
    assert result.f1_macro == 1.0
