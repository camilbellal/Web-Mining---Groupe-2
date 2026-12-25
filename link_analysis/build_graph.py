"""
build_graph.py : Link Analysis sur les hyperliens internes Wikipedia (Jeu -> Jeu).
Projet Web Mining MLSMM2153 - Groupe 2

Produit :
  - features_graph_temporal.csv : metriques sur snapshots annuels stricts G_{<= t}
  - features_graph_full.csv     : memes metriques sur le graphe complet (etat 2026)
  - features_graph_deepwalk.csv : embeddings DeepWalk (16D, Skip-gram)
  - link_analysis/gephi/        : nodes.csv, edges.csv (utf-8-sig) + .gexf
"""
import json
import os
import sys
import time
from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from scipy.sparse.csgraph import shortest_path
from tqdm import tqdm

# Permet d'importer modeling/baseline.py depuis la racine du repo
sys.path.insert(0, os.getcwd())
from modeling.baseline import load as load_kaggle  # noqa: E402

SEED = 42
BETWEENNESS_K = 500
DW_WALKS_PER_NODE = 10
DW_WALK_LENGTH = 40
DW_DIM = 16


def find_file(*candidates):
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Aucun fichier trouve parmi : {candidates}")


def compute_metrics_for_graph(G, betweenness_k=BETWEENNESS_K, seed=SEED):
    """Calcule l'ensemble des metriques de graphe validees sur un DiGraph donne."""
    nodes = list(G.nodes())
    n = len(nodes)
    if n == 0:
        return {}, {}

    G_undir = G.to_undirected()
    n_edges = G.number_of_edges()
    denom = max(n - 1, 1)

    # 1. Degres et centralites de degre
    in_deg = dict(G.in_degree())
    out_deg = dict(G.out_degree())
    tot_deg = dict(G.degree())
    in_deg_cent = {u: in_deg[u] / denom for u in nodes}
    out_deg_cent = {u: out_deg[u] / denom for u in nodes}
    deg_cent_undir = {u: G_undir.degree(u) / denom for u in nodes}

    recip_deg = {u: sum(1 for v in G.successors(u) if G.has_edge(v, u)) for u in nodes}
    asym_in_deg = {u: in_deg[u] - recip_deg[u] for u in nodes}

    # 2. Prestige : PageRank (alpha=0.85) et HITS (Hubs & Authorities)
    if n_edges > 0:
        pagerank = nx.pagerank(G, alpha=0.85)
        try:
            hubs, authorities = nx.hits(G, max_iter=500, normalized=True)
        except nx.PowerIterationFailedConvergence:
            try:
                hubs, authorities = nx.hits(G, max_iter=1500, tol=1e-5, normalized=True)
            except nx.PowerIterationFailedConvergence:
                hubs = {u: 0.0 for u in nodes}
                authorities = {u: 0.0 for u in nodes}
    else:
        pagerank = {u: 1.0 / n for u in nodes}
        hubs = {u: 0.0 for u in nodes}
        authorities = {u: 0.0 for u in nodes}

    # 3. Centralite d'intermediarite (exacte si n <= 500, sinon k=500)
    if n <= 2 or n_edges == 0:
        betweenness = {u: 0.0 for u in nodes}
    elif n <= betweenness_k:
        betweenness = nx.betweenness_centrality(G, normalized=True)
    else:
        betweenness = nx.betweenness_centrality(G, k=betweenness_k, normalized=True, seed=seed)

    # 4. Plus courts chemins exacts -> Centralite harmonique normalisee (entrante & sortante)
    if n > 1 and n_edges > 0:
        A = nx.to_scipy_sparse_array(G, nodelist=nodes, format="csr", dtype=np.float64)
        A.indices = A.indices.astype(np.int32)
        A.indptr = A.indptr.astype(np.int32)
        dist = shortest_path(A, directed=True, unweighted=True)
        with np.errstate(divide="ignore"):
            inv_dist = np.where((dist > 0) & np.isfinite(dist), 1.0 / dist, 0.0)
        hc_out_arr = inv_dist.sum(axis=1) / (n - 1)
        hc_in_arr = inv_dist.sum(axis=0) / (n - 1)
        harmonic_out = {nodes[i]: float(hc_out_arr[i]) for i in range(n)}
        harmonic_in = {nodes[i]: float(hc_in_arr[i]) for i in range(n)}
    else:
        harmonic_in = {u: 0.0 for u in nodes}
        harmonic_out = {u: 0.0 for u in nodes}

    # 5. Cohesion locale et sous-groupes : clustering, k-core, WCC, Louvain
    clustering = nx.clustering(G_undir)
    core_number = nx.core_number(G_undir)

    wcc_list = sorted(nx.weakly_connected_components(G), key=len, reverse=True)
    wcc_size, in_lcc = {}, {}
    for idx, comp in enumerate(wcc_list):
        sz = len(comp)
        for u in comp:
            wcc_size[u] = sz
            in_lcc[u] = int(idx == 0)

    if G_undir.number_of_edges() > 0:
        communities = sorted(nx.community.louvain_communities(G_undir, seed=seed), key=len, reverse=True)
        modularity = float(nx.community.modularity(G_undir, communities))
    else:
        communities = [{u} for u in nodes]
        modularity = 0.0

    comm_id, comm_size, comm_avg_pr = {}, {}, {}
    for idx, comm in enumerate(communities):
        sz = len(comm)
        avg_p = float(np.mean([pagerank[u] for u in comm]))
        for u in comm:
            comm_id[u] = idx
            comm_size[u] = sz
            comm_avg_pr[u] = avg_p

    # 6. Agregation structurelle de voisinage : X' = P X = D^{-1} A X (+ max)
    nbr_mean_pr, nbr_max_pr = {}, {}
    nbr_mean_indeg, nbr_max_indeg = {}, {}
    nbr_mean_hcin, nbr_max_hcin = {}, {}
    for u in nodes:
        nbrs = list(G_undir.neighbors(u))
        if nbrs:
            prs = [pagerank[v] for v in nbrs]
            inds = [in_deg[v] for v in nbrs]
            hcs = [harmonic_in[v] for v in nbrs]
            nbr_mean_pr[u] = float(np.mean(prs))
            nbr_max_pr[u] = float(np.max(prs))
            nbr_mean_indeg[u] = float(np.mean(inds))
            nbr_max_indeg[u] = float(np.max(inds))
            nbr_mean_hcin[u] = float(np.mean(hcs))
            nbr_max_hcin[u] = float(np.max(hcs))
        else:
            nbr_mean_pr[u] = 0.0
            nbr_max_pr[u] = 0.0
            nbr_mean_indeg[u] = 0.0
            nbr_max_indeg[u] = 0.0
            nbr_mean_hcin[u] = 0.0
            nbr_max_hcin[u] = 0.0

    node_metrics = {}
    for u in nodes:
        node_metrics[u] = {
            "in_degree": in_deg[u],
            "out_degree": out_deg[u],
            "total_degree": tot_deg[u],
            "in_out_ratio": (in_deg[u] + 1.0) / (out_deg[u] + 1.0),
            "asym_in_degree": asym_in_deg[u],
            "in_degree_cent": in_deg_cent[u],
            "out_degree_cent": out_deg_cent[u],
            "degree_cent_undir": deg_cent_undir[u],
            "harmonic_in": harmonic_in[u],
            "harmonic_out": harmonic_out[u],
            "betweenness": betweenness[u],
            "pagerank": pagerank[u],
            "hits_hub": hubs[u],
            "hits_authority": authorities[u],
            "clustering": clustering[u],
            "core_number": core_number[u],
            "wcc_size": wcc_size[u],
            "in_lcc": in_lcc[u],
            "comm_id": comm_id[u],  # utilise pour Gephi uniquement, exclu des CSV ML
            "comm_size": comm_size[u],
            "comm_avg_pr": comm_avg_pr[u],
            "nbr_mean_pr": nbr_mean_pr[u],
            "nbr_max_pr": nbr_max_pr[u],
            "nbr_mean_indeg": nbr_mean_indeg[u],
            "nbr_max_indeg": nbr_max_indeg[u],
            "nbr_mean_hcin": nbr_mean_hcin[u],
            "nbr_max_hcin": nbr_max_hcin[u],
        }

    stats = {
        "n_nodes": n,
        "n_edges": n_edges,
        "density": float(nx.density(G)) if n > 1 else 0.0,
        "reciprocity": float(nx.reciprocity(G)) if n_edges > 0 else 0.0,
        "n_wcc": len(wcc_list),
        "lcc_size": len(wcc_list[0]),
        "n_communities": len(communities),
        "modularity": modularity,
    }
    return node_metrics, stats


def compute_deepwalk_embeddings(G_undir, dim=DW_DIM, n_walks=DW_WALKS_PER_NODE, walk_len=DW_WALK_LENGTH, seed=SEED):
    """DeepWalk : marches aleatoires uniformes + Word2Vec Skip-gram."""
    rng = np.random.default_rng(seed)
    adj = {u: list(G_undir.neighbors(u)) for u in G_undir.nodes() if G_undir.degree(u) > 0}
    walks = []
    for u, nbrs in adj.items():
        for _ in range(n_walks):
            walk = [u]
            curr = u
            for _ in range(walk_len - 1):
                c_nbrs = adj[curr]
                curr = c_nbrs[rng.integers(len(c_nbrs))]
                walk.append(curr)
            walks.append(walk)

    model = Word2Vec(
        sentences=walks,
        vector_size=dim,
        window=5,
        min_count=1,
        sg=1,          # Skip-gram (cf. cours 4b, slide 97)
        workers=1,     # reproductibilite exacte
        epochs=10,
        seed=seed,
    )
    return {u: model.wv[u] for u in adj.keys()}


METRIC_KEYS = [
    "in_degree", "out_degree", "total_degree", "in_out_ratio", "asym_in_degree",
    "in_degree_cent", "out_degree_cent", "degree_cent_undir",
    "harmonic_in", "harmonic_out", "betweenness", "pagerank",
    "hits_hub", "hits_authority", "clustering", "core_number",
    "wcc_size", "in_lcc", "comm_size", "comm_avg_pr",
    "nbr_mean_pr", "nbr_max_pr", "nbr_mean_indeg", "nbr_max_indeg",
    "nbr_mean_hcin", "nbr_max_hcin",
]


def main():
    t0 = time.time()
    wiki_path = find_file("data/wiki_data.json", "wiki_data.json")
    split_path = find_file("split.csv", "data/split.csv")
    kaggle_path = find_file(
        "data/Video_Games_Sales_as_at_22_Dec_2016.csv",
        "Video_Games_Sales_as_at_22_Dec_2016.csv",
    )

    # 1. Chargement des donnees (UTF-8 explicite)
    with open(wiki_path, "r", encoding="utf-8") as f:
        wiki_data = json.load(f)
    split_df = pd.read_csv(split_path)
    df_kaggle = load_kaggle(kaggle_path)

    # Annee de premiere sortie par game_key (min(Year_of_Release))
    gkey_year_series = df_kaggle.groupby("game_key")["Year_of_Release"].min()
    gkey_year = {k: (int(v) if pd.notna(v) else None) for k, v in gkey_year_series.items()}

    # 2. Construction du graphe complet deduplique (sans found==False ni 'List of ...')
    valid_pages = {}
    key_to_page = {}
    wiki_by_key = {}
    page_years = defaultdict(list)

    for item in wiki_data:
        gkey = item["game_key"]
        wiki_by_key[gkey] = item
        found = bool(item.get("found", False))
        title = item.get("wiki_title")
        links = item.get("links", []) or []

        if found and title and not str(title).startswith("List of "):
            key_to_page[gkey] = title
            valid_pages.setdefault(title, set()).update(links)
            yr = gkey_year.get(gkey)
            if yr is not None:
                page_years[title].append(yr)

    page_min_year = {t: (min(yrs) if yrs else None) for t, yrs in page_years.items()}

    G_full = nx.DiGraph()
    G_full.add_nodes_from(valid_pages.keys())
    for u, links in valid_pages.items():
        for v in links:
            if v in valid_pages and u != v:
                G_full.add_edge(u, v)

    # 3. Calcul sur le graphe complet (etat 2026)
    print("\n--- [1/3] Calcul des metriques sur le graphe complet (etat 2026) ---")
    full_metrics, full_stats = compute_metrics_for_graph(G_full)
    print("Stats graphe complet :", full_stats)

    # Distance moyenne et diametre exacts sur la plus grande WCC (non orientee)
    lcc_nodes = list(max(nx.weakly_connected_components(G_full), key=len))
    A_lcc = nx.to_scipy_sparse_array(
        G_full.to_undirected().subgraph(lcc_nodes), nodelist=lcc_nodes, format="csr", dtype=np.float64
    )
    A_lcc.indices = A_lcc.indices.astype(np.int32)
    A_lcc.indptr = A_lcc.indptr.astype(np.int32)
    dist_lcc = shortest_path(A_lcc, directed=False, unweighted=True)
    n_lcc = len(lcc_nodes)
    print(
        f"Plus grande WCC ({n_lcc} noeuds) : plus court chemin moyen exact = "
        f"{dist_lcc.sum() / (n_lcc * (n_lcc - 1)):.3f}, diametre exact = {int(dist_lcc.max())}"
    )

    # 4. Calcul sur les snapshots annuels stricts G_{<= t}
    print("\n--- [2/3] Calcul des metriques sur les snapshots annuels stricts G_{<= t} ---")
    all_years = sorted({yr for yr in gkey_year.values() if yr is not None})
    print(f"Annees couvertes ({len(all_years)} snapshots) : {all_years[0]} -> {all_years[-1]}")

    snap_metrics_by_year = {}
    snap_summary = []
    for yr in tqdm(all_years, desc="Snapshots G_{<= t}"):
        eligible_nodes = [
            t for t in G_full.nodes()
            if page_min_year.get(t) is not None and page_min_year[t] <= yr
        ]
        G_t = G_full.subgraph(eligible_nodes).copy()
        m_t, s_t = compute_metrics_for_graph(G_t)
        snap_metrics_by_year[yr] = m_t
        snap_summary.append({"year": yr, **s_t})

    os.makedirs("link_analysis", exist_ok=True)
    pd.DataFrame(snap_summary).to_csv("link_analysis/temporal_snapshots_stats.csv", index=False)

    # 5. Embeddings DeepWalk (16D) sur le graphe complet non oriente
    print("\n--- [3/3] Calcul des embeddings DeepWalk (16D) ---")
    dw_vecs = compute_deepwalk_embeddings(G_full.to_undirected())
    print(f"Embeddings DeepWalk calcules pour {len(dw_vecs)} noeuds connectes.")

    # 6. Projection sur les 5 080 game_key de split.csv (0 + indicateurs binaires)
    rows_full, rows_temp, rows_dw = [], [], []
    for gkey in split_df["game_key"]:
        item = wiki_by_key.get(gkey, {})
        found = bool(item.get("found", False))
        title = item.get("wiki_title")
        is_list_page = int(found and bool(title) and str(title).startswith("List of "))
        yr = gkey_year.get(gkey)
        year_missing = int(yr is None)

        # --- Graphe complet ---
        if gkey in key_to_page:
            t = key_to_page[gkey]
            m = full_metrics[t]
            row_f = {
                "game_key": gkey,
                "gf_in_network": 1,
                "gf_is_list_page": 0,
                "gf_is_isolated": int(m["total_degree"] == 0),
            }
            for mk in METRIC_KEYS:
                row_f[f"gf_{mk}"] = m[mk]
        else:
            row_f = {
                "game_key": gkey,
                "gf_in_network": 0,
                "gf_is_list_page": is_list_page,
                "gf_is_isolated": 1,
            }
            for mk in METRIC_KEYS:
                row_f[f"gf_{mk}"] = 0.0
        rows_full.append(row_f)

        # --- Snapshots temporels G_{<= t} ---
        if gkey in key_to_page and yr is not None and key_to_page[gkey] in snap_metrics_by_year[yr]:
            t = key_to_page[gkey]
            m_t = snap_metrics_by_year[yr][t]
            row_t = {
                "game_key": gkey,
                "gt_in_network": 1,
                "gt_is_list_page": 0,
                "gt_year_missing": 0,
                "gt_is_isolated": int(m_t["total_degree"] == 0),
            }
            for mk in METRIC_KEYS:
                row_t[f"gt_{mk}"] = m_t[mk]
        else:
            row_t = {
                "game_key": gkey,
                "gt_in_network": 0,
                "gt_is_list_page": is_list_page,
                "gt_year_missing": year_missing,
                "gt_is_isolated": 1,
            }
            for mk in METRIC_KEYS:
                row_t[f"gt_{mk}"] = 0.0
        rows_temp.append(row_t)

        # --- DeepWalk ---
        vec = dw_vecs.get(key_to_page.get(gkey))
        row_d = {"game_key": gkey}
        for i in range(DW_DIM):
            row_d[f"dw_{i}"] = float(vec[i]) if vec is not None else 0.0
        rows_dw.append(row_d)

    df_full = pd.DataFrame(rows_full)
    df_temp = pd.DataFrame(rows_temp)
    df_dw = pd.DataFrame(rows_dw)

    for name, df_out in [
        ("features_graph_temporal.csv", df_temp),
        ("features_graph_full.csv", df_full),
        ("features_graph_deepwalk.csv", df_dw),
    ]:
        assert len(df_out) == len(split_df), f"Nombre de lignes incorrect dans {name}"
        assert df_out.isna().sum().sum() == 0, f"Valeurs manquantes detectees dans {name}"
        df_out.to_csv(name, index=False, encoding="utf-8")
        print(f"Exporte : {name} ({df_out.shape[0]} x {df_out.shape[1]})")

    # 7. Exports bruts pour Gephi (utf-8-sig pour Windows/accents + GEXF)
    gephi_dir = os.path.join("link_analysis", "gephi")
    os.makedirs(gephi_dir, exist_ok=True)
    nodes_rows = []
    for u in G_full.nodes():
        m = full_metrics[u]
        attrs = {
            "in_degree": int(m["in_degree"]),
            "out_degree": int(m["out_degree"]),
            "total_degree": int(m["total_degree"]),
            "asym_in_degree": int(m["asym_in_degree"]),
            "pagerank": float(m["pagerank"]),
            "betweenness": float(m["betweenness"]),
            "harmonic_in": float(m["harmonic_in"]),
            "hits_authority": float(m["hits_authority"]),
            "hits_hub": float(m["hits_hub"]),
            "clustering": float(m["clustering"]),
            "core_number": int(m["core_number"]),
            "community": int(m["comm_id"]),
            "community_size": int(m["comm_size"]),
            "in_lcc": int(m["in_lcc"]),
            "release_year": int(page_min_year[u]) if page_min_year.get(u) is not None else -1,
        }
        G_full.nodes[u].update(attrs)
        nodes_rows.append({"Id": u, "Label": u, **attrs})

    pd.DataFrame(nodes_rows).to_csv(
        os.path.join(gephi_dir, "nodes.csv"), index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(
        [{"Source": u, "Target": v, "Type": "Directed"} for u, v in G_full.edges()]
    ).to_csv(os.path.join(gephi_dir, "edges.csv"), index=False, encoding="utf-8-sig")

    nx.write_gexf(G_full, os.path.join(gephi_dir, "graph_games_full.gexf"))
    nx.write_gexf(G_full.subgraph(lcc_nodes).copy(), os.path.join(gephi_dir, "graph_games_lcc.gexf"))
    print(f"Exports Gephi sauvegardes dans {gephi_dir}/")
    print(f"\nTermine en {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
