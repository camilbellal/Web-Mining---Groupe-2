# Web Mining MLSMM2153 : Groupe 2

**Question :** peut-on mieux prédire les ventes mondiales d'un jeu vidéo (Global_Sales) en exploitant de l'information disponible en ligne ?

- **Dataset :** [Video Game Sales with Ratings](https://www.kaggle.com/datasets/rush4ratio/video-game-sales-with-ratings)
- **Cible :** log(Global_Sales)
- **Membres et rôles :** Camil Bellal (modélisation), Aurélien Deramaix (scraping et text mining), Balint Tancredi (link analysis)

## Structure
| Emplacement | Contenu |
|---|---|
| `data/` | Script de téléchargement, split train/test (`split.csv`), données Wikipédia (`wiki_data.json`) |
| `text_mining/` | Notebook de scraping, nettoyage, TF-IDF, Doc2Vec, BERT |
| `link_analysis/` | Graphe, centralités, PageRank, DeepWalk, export Gephi |
| `modeling/` | Baseline, modèle enrichi, ablation |
| `features_*.csv` (racine) | Variables de texte |

## Conventions communes
- **Clé d'entité :** `game_key` = titre en minuscules, sans ponctuation (fonction `game_key()` dans `modeling/baseline.py`)
- **Format des variables :** un CSV par source, une ligne par jeu, colonne `game_key` + une colonne par variable
- **Split :** `data/split.csv`, figé, identique pour tous les modèles

## Installation
```
pip install pandas scikit-learn kagglehub beautifulsoup4 requests gensim nltk sentence-transformers tqdm networkx scipy
```

## Reproduire les résultats
Toutes les commandes se lancent depuis la racine du repo.

```
# 1. Données Kaggle et split
python data/download_data.py
cp data/split.csv .

# 2. Variables de texte (facultatif, CSV déjà fournis) : exécuter
#    text_mining/scraping_and_text_mining.ipynb

# 3. Variables de graphe (facultatif, CSV déjà fournis)
python link_analysis/build_graph.py

# 4. Comparaison des représentations de texte
python modeling/baseline.py --data data/Video_Games_Sales_as_at_22_Dec_2016.csv --extra features_tfidf.csv features_doc2vec.csv features_bert.csv
mv results.csv results_representations.csv

# 5. Apport du texte et du graphe
python modeling/baseline.py --data data/Video_Games_Sales_as_at_22_Dec_2016.csv --extra features_text.csv link_analysis/features_graph.csv
mv results.csv results_final.csv

# 6. Graphiques et importance des variables : exécuter
#    modeling/modelisation.ipynb
```
