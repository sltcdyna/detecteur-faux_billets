# Équipe du projet

- Dyna Bezzaou — numéro étudiant : 82608924
- Melissa Bali — numéro étudiant : 82504825

# Projet MLP — classification des billets de banque

Le projet respecte les six livrables du sujet dans la structure suivante :

1. **Code Python commenté** — `01_Code_source_Python/src/run_project.py`
2. **Graphiques d'évolution du coût** — `02_Graphiques_cout/`
3. **Matrices de confusion** — `03_Matrices_confusion/`
4. **Tableau comparatif des expériences** — `04_Tableau_comparatif/`
5. **Rapport complet** — `05_Rapport/rapport_complet.tex` et `05_Rapport/rapport_complet.pdf`; version Markdown, annexes et figures dans `05_Rapport/`
6. **Présentation Beamer de 10 minutes** — `06_Presentation_Beamer/presentation_beamer.tex` et `06_Presentation_Beamer/presentation_beamer.pdf`
7. **Membres du binôme** — `contributions.md`

Les données brutes, les références et le sujet fourni par l'enseignant sont conservés dans `00_Sources/`.

## Relancer le projet

Depuis la racine du projet, créer un environnement virtuel, installer les dépendances
et lancer le script avec cet environnement :

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r 01_Code_source_Python/requirements.txt
./.venv/bin/python 01_Code_source_Python/src/run_project.py
```

Sur Windows, remplacer les exécutables Unix par les chemins suivants :

```powershell
.venv\Scripts\python.exe -m pip install -r 01_Code_source_Python/requirements.txt
.venv\Scripts\python.exe 01_Code_source_Python\src\run_project.py
```

Le script régénère les graphiques, l'historique des coûts, les matrices de confusion,
les tableaux comparatifs, les annexes et le rapport Markdown. Il prépare également
les ressources de la présentation Beamer.

Le découpage est réalisé avec une séparation stratifiée 80/20, les graines sont fixées
et les modèles manuels sont entraînés pendant 1000 époques afin de permettre la
reproduction des expériences décrites dans le sujet.
# detecteur-faux_billets
