"""Projections 2D et graphiques Altair.

Rendu des graphiques
--------------------
GitHub n'exécute pas le JavaScript des notebooks : un graphique Altair
interactif y apparaît vide. `configure_altair()` lit donc la variable
d'environnement `ALTAIR_RENDERER` :

- absente : rendu interactif habituel (Jupyter, VS Code) ;
- `png` / `svg` : images statiques, lisibles partout (GitHub compris).

`make notebook` exécute le notebook avec `ALTAIR_RENDERER=png`. En plus,
`save_chart()` exporte chaque figure en PNG (pour le README) et en HTML
autonome interactif (à ouvrir dans un navigateur).
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Sequence
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
from gensim.models.keyedvectors import KeyedVectors
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, confusion_matrix

from .config import FIGURES_DIR, RANDOM_STATE

_zoom_ids = itertools.count()


def configure_altair(renderer: str | None = None, scale_factor: float = 1.5) -> str:
    """Active le renderer Altair choisi (argument, sinon `ALTAIR_RENDERER`, sinon interactif)."""
    renderer = renderer or os.environ.get("ALTAIR_RENDERER", "default")
    alt.data_transformers.disable_max_rows()
    if renderer in {"png", "svg"}:
        alt.renderers.enable(renderer, scale_factor=scale_factor)
    else:
        alt.renderers.enable(renderer)
    return renderer


def save_chart(chart: alt.TopLevelMixin, name: str, directory: Path = FIGURES_DIR) -> Path:
    """Exporte un graphique en `<name>.png` (statique) et `<name>.html` (interactif)."""
    directory.mkdir(parents=True, exist_ok=True)
    chart.save(directory / f"{name}.png", scale_factor=2)
    chart.save(directory / f"{name}.html")
    return directory / f"{name}.png"


def _zoomable(chart: alt.Chart) -> alt.Chart:
    """Zoom / déplacement, avec un nom de paramètre unique par graphique."""
    return chart.add_params(alt.selection_interval(bind="scales", name=f"zoom_{next(_zoom_ids)}"))


# --------------------------------------------------------------------------- #
# Projections
# --------------------------------------------------------------------------- #
def reduce_dimensions(embeddings: np.ndarray, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Projette une matrice (n, d) en 2D : colonnes `pca_x`, `pca_y`, `tsne_x`, `tsne_y`."""
    pca_xy = PCA(n_components=2, random_state=random_state).fit_transform(embeddings)
    tsne_xy = TSNE(
        n_components=2,
        random_state=random_state,
        init="pca",
        learning_rate="auto",
        perplexity=min(30.0, (len(embeddings) - 1) / 3),
        max_iter=400,
    ).fit_transform(embeddings)
    return pd.DataFrame(
        {
            "pca_x": pca_xy[:, 0],
            "pca_y": pca_xy[:, 1],
            "tsne_x": tsne_xy[:, 0],
            "tsne_y": tsne_xy[:, 1],
        }
    )


def pca_2d(matrix: np.ndarray, random_state: int = RANDOM_STATE) -> np.ndarray:
    return PCA(n_components=2, random_state=random_state).fit_transform(matrix)


def neighborhood_frame(keyed: KeyedVectors, query: str, k: int = 12) -> pd.DataFrame:
    """Mot cherché + ses k voisins au cosinus, projetés en 2D (PCA)."""
    if query not in keyed:
        raise KeyError(f"« {query} » n'est pas dans le vocabulaire.")
    pairs = keyed.most_similar(query, topn=k)
    words = [query] + [word for word, _score in pairs]
    xy = pca_2d(np.vstack([np.asarray(keyed[w], dtype=float) for w in words]))
    return pd.DataFrame(
        {
            "x": xy[:, 0],
            "y": xy[:, 1],
            "word": words,
            "role": ["requête"] + ["voisin"] * k,
            "cosine": [1.0] + [float(score) for _word, score in pairs],
        }
    )


def family_frame(keyed: KeyedVectors, words: Sequence[str]) -> pd.DataFrame:
    """Projette en 2D une petite famille de mots (ceux présents dans le vocabulaire)."""
    present = [word for word in words if word in keyed]
    xy = pca_2d(np.vstack([np.asarray(keyed[w], dtype=float) for w in present]))
    return pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "word": present})


# --------------------------------------------------------------------------- #
# Graphiques
# --------------------------------------------------------------------------- #
def scatter_pca_tsne(
    df: pd.DataFrame,
    color: str,
    tooltip: list[str],
    title_prefix: str,
    point_size: int = 100,
) -> alt.HConcatChart:
    """Deux nuages côte à côte : PCA | t-SNE."""

    def panel(method: str, label: str) -> alt.Chart:
        chart = (
            alt.Chart(df)
            .mark_circle(size=point_size)
            .encode(
                x=alt.X(f"{method}_x:Q", title=f"{label} 1"),
                y=alt.Y(f"{method}_y:Q", title=f"{label} 2"),
                color=f"{color}:N",
                tooltip=tooltip,
            )
            .properties(width=340, height=340, title=f"{label} - {title_prefix}")
        )
        return _zoomable(chart)

    return panel("pca", "PCA") | panel("tsne", "t-SNE")


def labeled_plane(df: pd.DataFrame, title: str) -> alt.LayerChart:
    """Nuage PCA où chaque point porte son mot, coloré par rôle (requête / voisin)."""
    base = alt.Chart(df).encode(
        x=alt.X("x:Q", title="PCA 1"),
        y=alt.Y("y:Q", title="PCA 2"),
        tooltip=["word", "role", alt.Tooltip("cosine:Q", format=".3f")],
    )
    points = _zoomable(base.mark_circle(size=110).encode(color="role:N"))
    texts = base.mark_text(align="left", dx=7, dy=3, fontSize=12).encode(text="word:N")
    return (points + texts).properties(width=380, height=380, title=title)


def labeled_family(df: pd.DataFrame, title: str) -> alt.LayerChart:
    """Nuage PCA d'une famille de mots, chaque point étiqueté."""
    base = alt.Chart(df).encode(
        x=alt.X("x:Q", title="PCA 1"),
        y=alt.Y("y:Q", title="PCA 2"),
        tooltip=["word"],
    )
    points = _zoomable(base.mark_circle(size=120, color="#005293"))
    texts = base.mark_text(align="left", dx=7, dy=3, fontSize=13).encode(text="word:N")
    return (points + texts).properties(width=380, height=380, title=title)


def _heatmap(melt: pd.DataFrame, x: str, y: str, value: str, title: str) -> alt.LayerChart:
    heatmap = (
        alt.Chart(melt)
        .mark_rect()
        .encode(
            x=alt.X(f"{x}:N", title=x),
            y=alt.Y(f"{y}:N", title=y),
            color=alt.Color(f"{value}:Q", scale=alt.Scale(scheme="blues")),
            tooltip=[f"{y}:N", f"{x}:N", f"{value}:Q"],
        )
        .properties(width=300, height=300, title=title)
    )
    text = heatmap.mark_text(baseline="middle").encode(
        text=f"{value}:Q",
        color=alt.condition(
            alt.datum[value] > 0.5 * melt[value].max(),
            alt.value("white"),
            alt.value("black"),
        ),
    )
    return heatmap + text


def clustering_confusion(
    true_labels: Sequence[int],
    synchronized_labels: Sequence[int],
    title: str,
    topic_names: Sequence[str],
) -> alt.LayerChart:
    """Matrice de confusion du clustering (clusters déjà réalignés)."""
    cm = confusion_matrix(true_labels, synchronized_labels)
    cm_df = pd.DataFrame(
        cm,
        columns=[f"cluster {i}" for i in range(cm.shape[1])],
        index=[f"{i} ({topic_names[i]})" for i in range(cm.shape[0])],
    )
    melt = cm_df.reset_index().melt(id_vars="index", var_name="prédit", value_name="n")
    melt = melt.rename(columns={"index": "vrai"})
    accuracy = accuracy_score(true_labels, synchronized_labels)
    return _heatmap(melt, "prédit", "vrai", "n", f"{title} (accuracy {accuracy:.3f})")


def classification_confusion(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    title: str,
) -> alt.LayerChart:
    """Matrice de confusion d'un classifieur supervisé."""
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    cm_df = pd.DataFrame(cm, columns=list(labels), index=list(labels))
    melt = cm_df.reset_index().melt(id_vars="index", var_name="prédit", value_name="n")
    melt = melt.rename(columns={"index": "vrai"})
    return _heatmap(melt, "prédit", "vrai", "n", title)
