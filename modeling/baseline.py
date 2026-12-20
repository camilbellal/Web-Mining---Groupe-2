"""
baseline.py : baseline + protocole d'evaluation reutilisable
Projet Web Mining MLSMM2153, groupe 2 (Video Game Sales with Ratings)

Usage :
  python baseline.py --data data/Video_Games_Sales_as_at_22_Dec_2016.csv
  python baseline.py --data data/... --extra features_text.csv features_graph.csv

Format attendu des CSV de variables (--extra) : une ligne par jeu,
une colonne "game_key" (meme cle que ci-dessous) + une colonne par variable.
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit

SEED = 42
LEAKY = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"]  # Global_Sales = leur somme
LOW_CARD = ["Platform", "Genre", "Rating"]                    # one-hot
HIGH_CARD = ["Publisher", "Developer"]                        # frequency encoding (train only)
NUM = ["Year_of_Release", "Critic_Score", "Critic_Count", "User_Score", "User_Count"]
GRID = {"learning_rate": [0.05, 0.1], "max_depth": [None, 6], "max_iter": [200, 500]}


def game_key(name):
    """Cle d'entite partagee par tout le groupe : titre normalise."""
    s = re.sub(r"[^a-z0-9 ]", " ", str(name).lower())
    return re.sub(r"\s+", " ", s).strip()


def load(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["Name", "Global_Sales"])
    df["User_Score"] = pd.to_numeric(df["User_Score"], errors="coerce")  # "tbd" -> NaN
    df = df[df["Critic_Score"].notna()].copy()  # FILTRE A VALIDER AVEC LE GROUPE
    df["game_key"] = df["Name"].map(game_key)
    df["y"] = np.log(df["Global_Sales"])  # cible asymetrique -> log (min = 0.01, donc pas de log(0))
    return df.drop(columns=LEAKY).reset_index(drop=True)


def get_split(df, path="split.csv"):
    """Split train/test par jeu (pas par ligne), fige dans split.csv pour tout le groupe."""
    if os.path.exists(path):
        return pd.read_csv(path)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    _, te = next(gss.split(df, groups=df["game_key"]))
    test_keys = set(df.loc[te, "game_key"])
    split = pd.DataFrame({"game_key": df["game_key"].unique()})
    split["set"] = np.where(split["game_key"].isin(test_keys), "test", "train")
    split.to_csv(path, index=False)
    return split


def build_X(df, train_mask, extra=None):
    X = df[NUM].copy()
    X = X.join(pd.get_dummies(df[LOW_CARD], dummy_na=True, dtype=float))
    for c in HIGH_CARD:
        freq = df.loc[train_mask, c].value_counts()  # calcule sur le train uniquement
        X[c + "_freq"] = df[c].map(freq).fillna(0)
    if extra is not None:
        extra = extra.drop_duplicates("game_key")
        add = df[["game_key"]].merge(extra, on="game_key", how="left").drop(columns="game_key")
        X = X.join(add)
    return X


def evaluate(df, split, extra=None, label="baseline"):
    train_keys = split.loc[split["set"] == "train", "game_key"]
    train_mask = df["game_key"].isin(train_keys).values
    X, y = build_X(df, train_mask, extra), df["y"].values
    Xtr, ytr, Xte, yte = X[train_mask], y[train_mask], X[~train_mask], y[~train_mask]

    # Meme algo, meme grille, meme CV pour tous les jeux de variables
    gs = GridSearchCV(
        HistGradientBoostingRegressor(random_state=SEED), GRID,
        cv=GroupKFold(n_splits=5), scoring="neg_root_mean_squared_error", n_jobs=-1,
    )
    gs.fit(Xtr, ytr, groups=df.loc[train_mask, "game_key"].values)
    pred = gs.predict(Xte)

    res = {
        "model": label,
        "n_features": X.shape[1],
        "cv_rmse": -gs.best_score_,
        "test_rmse": mean_squared_error(yte, pred) ** 0.5,
        "test_mae": mean_absolute_error(yte, pred),
        "test_r2": r2_score(yte, pred),
        "best_params": gs.best_params_,
    }
    print(res)
    return res


def dummy(df, split):
    train_mask = df["game_key"].isin(split.loc[split["set"] == "train", "game_key"]).values
    y = df["y"].values
    pred = DummyRegressor().fit(np.zeros((train_mask.sum(), 1)), y[train_mask]).predict(
        np.zeros(((~train_mask).sum(), 1)))
    res = {"model": "dummy_mean", "test_rmse": mean_squared_error(y[~train_mask], pred) ** 0.5,
           "test_mae": mean_absolute_error(y[~train_mask], pred), "test_r2": r2_score(y[~train_mask], pred)}
    print(res)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--extra", nargs="*", default=[])
    args = ap.parse_args()

    df = load(args.data)
    split = get_split(df)
    print(f"{len(df)} lignes, {df['game_key'].nunique()} jeux uniques")

    results = [dummy(df, split), evaluate(df, split)]
    extras = {os.path.basename(p): pd.read_csv(p) for p in args.extra}
    for name, ex in extras.items():  # ablation : chaque source seule
        results.append(evaluate(df, split, ex, label=f"baseline+{name}"))
    if len(extras) > 1:              # toutes les sources ensemble
        allx = None
        for ex in extras.values():
            allx = ex if allx is None else allx.merge(ex, on="game_key", how="outer")
        results.append(evaluate(df, split, allx, label="baseline+all"))

    pd.DataFrame(results).to_csv("results.csv", index=False)
