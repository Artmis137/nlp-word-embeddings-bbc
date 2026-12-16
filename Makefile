.DEFAULT_GOAL := help
NOTEBOOK := notebooks/tp2_word_embeddings.ipynb

help: ## Affiche cette aide
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

install: ## Crée l'environnement (uv)
	uv sync

lint: ## Vérifie le style (ruff)
	uv run ruff check src tests
	uv run ruff format --check src tests

format: ## Formate le code (ruff)
	uv run ruff format src tests
	uv run ruff check --fix src tests

test: ## Lance les tests unitaires
	uv run pytest

notebook: ## Réexécute le notebook (graphiques statiques, lisibles sur GitHub)
	ALTAIR_RENDERER=png uv run jupyter nbconvert --to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=1800 $(NOTEBOOK)

lab: ## Ouvre Jupyter Lab (graphiques interactifs)
	uv run jupyter lab

report: ## Compile le rapport LaTeX (tectonic)
	cd reports/rapport && tectonic rapport.tex && mv rapport.pdf Mamadou_NIMAGA-Yhan_YOUNTADArapport.pdf

.PHONY: help install lint format test notebook lab report
