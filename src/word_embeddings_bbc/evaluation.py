"""Évaluation des représentations d'articles : clustering et classification."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .config import RANDOM_STATE


def apply_kmeans(
    embeddings: np.ndarray,
    n_clusters: int = 5,
    n_init: int = 50,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """KMeans avec beaucoup d'initialisations, pour un résultat stable."""
    model = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=random_state)
    return model.fit_predict(embeddings)


def synchronize_labels(real_labels: Sequence[int], predicted_labels: Sequence[int]) -> list[int]:
    """Renomme les clusters pour coller au mieux aux vraies classes (algorithme hongrois)."""
    cm = confusion_matrix(real_labels, predicted_labels)
    row_indices, col_indices = linear_sum_assignment(-cm)
    labels = np.unique(np.concatenate([np.asarray(real_labels), np.asarray(predicted_labels)]))
    mapping = {labels[col]: labels[row] for row, col in zip(row_indices, col_indices, strict=True)}
    return [int(mapping[label]) for label in predicted_labels]


@dataclass
class ClassificationResult:
    """Scores d'un classifieur sur le jeu de test."""

    name: str
    accuracy: float
    f1_macro: float
    y_true: np.ndarray = field(repr=False)
    y_pred: np.ndarray = field(repr=False)


def classify_documents(
    name: str,
    x_train: np.ndarray,
    y_train: Sequence[str],
    x_test: np.ndarray,
    y_test: Sequence[str],
    random_state: int = RANDOM_STATE,
) -> ClassificationResult:
    """Régression logistique sur des représentations d'articles déjà calculées."""
    clf = LogisticRegression(max_iter=2000, random_state=random_state)
    clf.fit(x_train, list(y_train))
    pred = clf.predict(x_test)
    y_true = np.asarray(list(y_test))
    return ClassificationResult(
        name=name,
        accuracy=float(accuracy_score(y_true, pred)),
        f1_macro=float(f1_score(y_true, pred, average="macro")),
        y_true=y_true,
        y_pred=pred,
    )
