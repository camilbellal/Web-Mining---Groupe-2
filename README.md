# Web Mining MLSMM2153 : Groupe 2

**Question :** peut-on mieux prédire les ventes mondiales d'un jeu vidéo (Global_Sales)
en exploitant de l'information disponible en ligne ?

- **Dataset :** [Video Game Sales with Ratings](https://www.kaggle.com/datasets/rush4ratio/video-game-sales-with-ratings)
- **Cible :** log(1 + Global_Sales)
- **Membres :** Camil Bellal (modélisation), Balint Tancredi (), Aurélien Deramaix ()

## Structure
| Dossier | Contenu |
|---|---|
| `data/` | Script de téléchargement, dataset Kaggle, split train/test (`split.csv`) |
| `scraping/` | Collecte des pages web par jeu |
| `text_mining/` | TF-IDF, Doc2Vec, BERT |
| `link_analysis/` | Graphe, centralités, PageRank, export Gephi |
| `modeling/` | Baseline, modèle enrichi, ablation |

eatures_graph.csv
