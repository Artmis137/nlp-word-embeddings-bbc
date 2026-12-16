# Word embeddings statiques sur BBC News — Word2Vec vs fastText

[![CI](https://github.com/Artmis137/nlp-word-embeddings-bbc/actions/workflows/ci.yml/badge.svg)](https://github.com/Artmis137/nlp-word-embeddings-bbc/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![uv](https://img.shields.io/badge/env-uv-purple)

**Mamadou NIMAGA · Yhan YOUNTADA** — Master 1 MLSD, NLP (TP2)

Étude comparative d'embeddings *statiques* (un mot = un vecteur, quel que soit le contexte) sur
le corpus **BBC News** (2 225 articles, 5 rubriques). On compare un Word2Vec pré-entraîné sur
Google News à un Word2Vec et un fastText appris uniquement sur les articles d'entraînement
BBC, de l'analyse qualitative des espaces de vecteurs jusqu'à la classification d'articles.

📓 [Notebook](notebooks/tp2_word_embeddings.ipynb) · 📄 [Rapport (PDF, 1 page)](reports/rapport/Mamadou_NIMAGA-Yhan_YOUNTADArapport.pdf) · 📊 [Métriques](reports/metrics.json)

## Résultats

| Représentation des articles | KMeans — accuracy¹ | Régression logistique — accuracy² | F1 macro² |
|---|:---:|:---:|:---:|
| Word2Vec Google News (pré-entraîné, 3 M mots) | 0.901 | 0.961 | 0.959 |
| **Word2Vec BBC** (skip-gram) | **0.946** | **0.980** | **0.980** |
| fastText BBC (skip-gram + n-grammes 3–6) | 0.931 | 0.978 | 0.978 |

<sub>¹ Corpus entier, clusters alignés sur les rubriques par l'algorithme hongrois. ² Jeu de
test (25 %, stratifié, 557 articles), jamais vu par les modèles BBC. Article = moyenne des vecteurs de ses tokens.</sub>

**Ce qu'on retient**

- **Spécialiser bat généraliser** : appris sur ~1 700 articles, les modèles BBC battent Google
  News (~100 milliards de mots) sur les deux tâches, car leurs vecteurs portent le vocabulaire et
  les rubriques de la BBC.
- **Le voisinage d'un mot reflète le corpus** : dans Google News, `football` est entouré
  d'autres sports et de fautes de frappe (`footbal`, `fooball`). Dans BBC, ses voisins sont
  bruités : trop peu de données pour un mot isolé. Ce bruit disparaît dans la moyenne d'un
  article.
- **Les analogies sont des régularités, pas des règles** : `king − man + woman → queen`
  fonctionne, `paris − france + italy` ne donne pas `rome`.
- **fastText gère l'orthographe, pas la nouveauté** : `goverment → government, governmental`
  grâce aux n-grammes, mais `brexit` (inconnu en 2004–2005) obtient des voisins absurdes.

<table>
<tr>
<td><img src="reports/figures/keywords_word2vec_bbc.png" alt="Mots-clés, Word2Vec BBC"></td>
<td><img src="reports/figures/articles_word2vec_bbc.png" alt="Articles, Word2Vec BBC"></td>
</tr>
<tr>
<td align="center"><sub>Mots-clés des rubriques, Word2Vec BBC (PCA | t-SNE)</sub></td>
<td align="center"><sub>Articles projetés en 2D, Word2Vec BBC (PCA | t-SNE)</sub></td>
</tr>
</table>

![Matrices de confusion KMeans](reports/figures/kmeans_confusion.png)

## Démarche

| # | Étape | Méthode |
|---|---|---|
| 1 | Mots-clés par rubrique | TF-IDF moyen dans la rubrique − hors rubrique |
| 2 | Géométrie de l'espace | Projection PCA / t-SNE des mots-clés |
| 3 | Voisinages | k plus proches voisins au cosinus |
| 4 | Analogies | `b − a + c`, parallélogramme de Mikolov |
| 5 | Apprentissage sur BBC | Word2Vec et fastText skip-gram, 300 d, 20 époques |
| 6 | Mots hors vocabulaire | fautes, mots rares, mots postérieurs au corpus |
| 7 | Clustering | moyenne des vecteurs + KMeans + algorithme hongrois |
| 8 | Classification | moyenne des vecteurs + régression logistique |

## Structure du dépôt

```
.
├── src/word_embeddings_bbc/     # package : données, modèles, évaluation, graphiques
│   ├── config.py                #   constantes (graine, URL, chemins)
│   ├── data.py                  #   chargement, tokenisation, mots-clés TF-IDF, split
│   ├── embeddings.py            #   Word2Vec / fastText, requêtes, vecteurs d'articles
│   ├── evaluation.py            #   KMeans, algorithme hongrois, régression logistique
│   └── visualization.py         #   PCA / t-SNE, graphiques Altair, export des figures
├── notebooks/
│   └── tp2_word_embeddings.ipynb  # analyse complète, exécutée
├── reports/
│   ├── figures/                 # chaque figure en PNG (statique) et en HTML (interactif)
│   ├── metrics.json             # métriques produites par le notebook
│   └── rapport/                 # rapport LaTeX (source + PDF)
├── tests/                       # tests unitaires (pytest)
├── .github/workflows/ci.yml     # lint + tests à chaque push
├── Makefile                     # commandes du projet
├── pyproject.toml               # dépendances et configuration des outils
└── uv.lock                      # versions figées
```

## Reproduire

Prérequis : [uv](https://docs.astral.sh/uv/). Il installe lui-même Python 3.12 si nécessaire.

```bash
git clone https://github.com/Artmis137/nlp-word-embeddings-bbc.git
cd nlp-word-embeddings-bbc
make install      # uv sync : environnement + dépendances
make test         # tests unitaires
make lab          # Jupyter Lab, graphiques interactifs
make notebook     # réexécute le notebook de bout en bout (≈ 4 min)
make help         # toutes les commandes
```

| Ressource | Détail |
|---|---|
| Données | BBC News, lues depuis `https://cifre.s3.eu-north-1.amazonaws.com/BBC_complete.csv` |
| Modèle pré-entraîné | `word2vec-google-news-300` (gensim-data, ~1,7 Go téléchargés une fois dans `~/gensim-data`) |
| Mémoire | ~5 Go de RAM (le modèle Google News occupe ~3,6 Go) |
| Reproductibilité | graine fixe (`RANDOM_STATE = 75006`), `workers=1`, versions figées dans `uv.lock` |

### Graphiques : interactifs en local, statiques sur GitHub

Les graphiques sont faits avec [Altair](https://altair-viz.github.io/) (Vega-Lite). GitHub
n'exécute pas le JavaScript des notebooks : un graphique interactif y apparaîtrait vide. Le
rendu est donc piloté par la variable `ALTAIR_RENDERER` :

| Contexte | Rendu |
|---|---|
| `make lab` / Jupyter / VS Code | interactif (zoom, déplacement, infobulles) |
| `make notebook` (version publiée) | images PNG intégrées au notebook, lisibles sur GitHub |
| `reports/figures/*.html` | chaque figure en page HTML autonome et interactive : télécharger puis ouvrir dans un navigateur |

## Qualité

- Code factorisé dans un package typé ; le notebook ne fait qu'orchestrer et commenter.
- 13 tests unitaires : tokenisation, mots-clés, split stratifié, moyennes de vecteurs,
  analogies, alignement hongrois, classification. Un test vérifie aussi que Word2Vec apprend
  réellement (voisins cohérents sur un corpus synthétique), pour détecter un modèle resté à
  son initialisation aléatoire.
- `ruff` (lint + format) et `pytest` en intégration continue (GitHub Actions). La CI ne
  télécharge ni le corpus ni Google News.

## Rapport

```bash
make report       # compile reports/rapport/rapport.tex avec Tectonic
```
