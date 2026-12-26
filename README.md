# Web Mining MLSMM2153 : Groupe 2

**Question :** *Peut-on mieux prédire les ventes mondiales d'un jeu vidéo (Global_Sales)*
en exploitant de l'information disponible en ligne ?

- **Dataset :** [Video Game Sales with Ratings](https://www.kaggle.com/datasets/rush4ratio/video-game-sales-with-ratings)
- **Cible :** log(1 + Global_Sales)
- **Membres et rôles :** Camil Bellal (modélisation), Balint Tancredi (Link analysis), Aurélien Deramaix (Scraping & Text mining)

## Structure
| Dossier | Contenu |
|---|---|
| `data/` | Script de téléchargement, dataset Kaggle, split train/test (`split.csv`) |
| `scraping/` | Collecte des pages web par jeu |
| `text_mining/` | TF-IDF, Doc2Vec, BERT |
| `link_analysis/` | Graphe, centralités, PageRank, export Gephi |
| `modeling/` | Baseline, modèle enrichi, ablation |

## Conventions communes
- **Clé d'entité :** `game_key` = titre en minuscules, sans ponctuation (fonction `game_key()` dans `modeling/baseline.py`)
- **Format des variables livrées :** un CSV par source, une ligne par jeu, colonne `game_key` + une colonne par variable
- **Split :** `split.csv`, figé, identique pour tous les modèles
## Installation
pip install pandas scikit-learn kagglehub
## Reproduire les résultats
Toutes les commandes se lancent depuis la racine du repo.
# 1. Télécharger les données (copie le CSV dans data/)
python data/download_data.py
# 2. Baseline
python modeling/baseline.py --data data/Video_Games_Sales_as_at_22_Dec_2016.csv
# 3. Modèle enrichi + ablation
python modeling/baseline.py --data data/Video_Games_Sales_as_at_22_Dec_2016.csv --extra features_text.csv f
