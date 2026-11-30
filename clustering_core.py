"""
Core ML logic for Lab Exercise 7 - K-Means vs K-Medoids on Ola customer profiles.
Kept separate from the Streamlit UI so every step is easy to read / test / viva.
"""
import time
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, pairwise_distances,
                             pairwise_distances_argmin, silhouette_score)
from sklearn.preprocessing import StandardScaler

# Numeric behavioural features used for clustering.
# Excluded on purpose: Customer ID (identifier), 'Ride Values Imputed' (data-quality flag),
# and categorical columns (Vehicle Type, Pickup/Drop Location, Payment Method) - these are
# only used afterwards to *describe* the clusters.
FEATURES = ["Avg VTAT", "Avg CTAT", "Booking Value", "Ride Distance",
            "Driver Ratings", "Customer Rating"]
SHORT = {"Avg VTAT": "Vehicle Arrival Time", "Avg CTAT": "Customer Arrival Time",
         "Booking Value": "Booking Value", "Ride Distance": "Ride Distance",
         "Driver Ratings": "Driver Rating", "Customer Rating": "Customer Rating"}
CATEGORICAL = ["Vehicle Type", "Payment Method", "Pickup Location", "Drop Location"]
SILHOUETTE_SAMPLE = 10_000   # silhouette is O(n^2); same sample used for both algorithms


# ----------------------------------------------------------------- 1. preprocessing
def clean(df: pd.DataFrame):
    """Drop duplicates / missing values / non-physical values. Returns (clean_df, report)."""
    n0 = len(df)
    out = df.drop_duplicates().dropna(subset=FEATURES)
    out = out[out["Driver Ratings"].between(0, 5) & out["Customer Rating"].between(0, 5)]
    out = out[(out[["Avg VTAT", "Avg CTAT", "Booking Value", "Ride Distance"]] >= 0).all(axis=1)]
    out = out.reset_index(drop=True)
    return out, {"rows_before": n0, "rows_after": len(out), "removed": n0 - len(out),
                 "missing_cells": int(df[FEATURES].isna().sum().sum()),
                 "duplicates": int(df.duplicated().sum())}


def iqr_outliers(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in FEATURES:
        q1, q3 = df[c].quantile([.25, .75]); iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n = int(((df[c] < lo) | (df[c] > hi)).sum())
        rows.append({"Feature": c, "Lower fence": lo, "Upper fence": hi,
                     "Outliers": n, "% outliers": 100 * n / len(df)})
    return pd.DataFrame(rows)


def scale(df: pd.DataFrame):
    scaler = StandardScaler()
    X = scaler.fit_transform(df[FEATURES])
    return X, scaler


# ----------------------------------------------------------------- evaluation helpers
def evaluate(X, labels, seed=42) -> dict:
    """Silhouette (sampled), Davies-Bouldin, Calinski-Harabasz on the SAME data/labels."""
    if len(np.unique(labels)) < 2:
        return {"Silhouette": np.nan, "Davies-Bouldin": np.nan, "Calinski-Harabasz": np.nan}
    ss = min(SILHOUETTE_SAMPLE, len(X))
    return {"Silhouette": silhouette_score(X, labels, sample_size=ss, random_state=seed),
            "Davies-Bouldin": davies_bouldin_score(X, labels),
            "Calinski-Harabasz": calinski_harabasz_score(X, labels)}


def find_elbow(ks, curve) -> int:
    """Kneedle-style elbow: the point farthest from the straight line joining the end points."""
    ks, curve = np.asarray(ks, float), np.asarray(curve, float)
    x = (ks - ks[0]) / (ks[-1] - ks[0]); y = (curve - curve.min()) / (np.ptp(curve) + 1e-12)
    d = np.abs((y[-1] - y[0]) * x - (x[-1] - x[0]) * y + x[-1] * y[0] - y[-1] * x[0])
    return int(ks[int(np.argmax(d))])


# ----------------------------------------------------------------- 2. K-Means
def kmeans_fit(X, k, seed=42):
    t = time.perf_counter()
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    return km.labels_, km.cluster_centers_, km.inertia_, time.perf_counter() - t


def kmeans_sweep(X, k_min, k_max, seed=42) -> pd.DataFrame:
    rows = []
    for k in range(k_min, k_max + 1):
        lab, _, inertia, _ = kmeans_fit(X, k, seed)
        rows.append({"k": k, "Inertia (WCSS)": inertia, **evaluate(X, lab, seed)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- 3. K-Medoids
def kmedoids_fit(D, k, seed=42, n_init=5, max_iter=100, init=None):
    """
    K-Medoids (Voronoi-iteration / 'alternate' PAM) on a precomputed distance matrix D.
      1. k-medoids++ seeding   2. assign every point to nearest medoid
      3. in each cluster, the new medoid = the member with the smallest total distance to the others
      4. repeat until medoids stop changing.  Best of n_init restarts (lowest total cost) is kept.
    Medoids are always ACTUAL data points -> directly interpretable, robust to outliers.
    """
    rng = np.random.default_rng(seed); n = len(D); best = None
    for _ in range(1 if init is not None else n_init):
        if init is not None:                       # warm start (used by the outlier experiment)
            med = np.array(init)
        else:
            med = [int(rng.integers(n))]
            for _ in range(k - 1):
                d2 = D[:, med].min(axis=1) ** 2
                med.append(int(rng.choice(n, p=d2 / d2.sum())))
            med = np.array(med)
        for _ in range(max_iter):
            lab = D[:, med].argmin(axis=1)
            new = med.copy()
            for j in range(k):
                idx = np.where(lab == j)[0]
                if len(idx):
                    new[j] = idx[D[np.ix_(idx, idx)].sum(axis=1).argmin()]
            if np.array_equal(new, med):
                break
            med = new
        lab = D[:, med].argmin(axis=1)
        cost = D[np.arange(n), med[lab]].sum()
        if best is None or cost < best[0]:
            best = (cost, med, lab)
    return best  # cost, medoid indices, labels


def kmedoids_sweep(Xs, D, k_min, k_max, seed=42) -> pd.DataFrame:
    rows = []
    for k in range(k_min, k_max + 1):
        cost, med, lab = kmedoids_fit(D, k, seed)
        rows.append({"k": k, "Total cost": cost,
                     "Silhouette": silhouette_score(D, lab, metric="precomputed"),
                     "Davies-Bouldin": davies_bouldin_score(Xs, lab),
                     "Calinski-Harabasz": calinski_harabasz_score(Xs, lab)})
    return pd.DataFrame(rows)


def run_kmedoids(X, k, sample_n, seed=42):
    """Fit on a random sample (O(n^2) memory), then assign ALL points to the nearest medoid
    so that both algorithms are evaluated on exactly the same full dataset."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(sample_n, len(X)), replace=False)
    t = time.perf_counter()
    D = pairwise_distances(X[idx])
    cost, med_local, _ = kmedoids_fit(D, k, seed)
    med_idx = idx[med_local]                       # indices into the full dataset
    labels = pairwise_distances_argmin(X, X[med_idx])
    return labels, med_idx, cost, time.perf_counter() - t


# ----------------------------------------------------------------- interpretation
def project_2d(X):
    pca = PCA(n_components=2, random_state=0).fit(X)
    return pca, pca.transform(X)


def describe_center(z: pd.Series, thr=0.45) -> str:
    """Turn a standardised centre (z-scores) into a human label."""
    parts = [(abs(v), ("High " if v > 0 else "Low ") + SHORT[f]) for f, v in z.items() if abs(v) >= thr]
    parts.sort(reverse=True)
    return ", ".join(p for _, p in parts[:3]) or "Average / balanced profile"


def profile(df, labels, centre_z: pd.DataFrame) -> pd.DataFrame:
    """Cluster profile in original units + dominant categories + auto label."""
    g = df.assign(Cluster=labels).groupby("Cluster")
    out = g[FEATURES].mean().round(2)
    out.insert(0, "Customers", g.size())
    out.insert(1, "Share %", (100 * g.size() / len(df)).round(1))
    for c in ["Vehicle Type", "Payment Method"]:
        out[f"Top {c}"] = g[c].agg(lambda s: s.value_counts().index[0])
    out["Profile"] = [describe_center(centre_z.loc[i]) for i in out.index]
    return out


def match_centres(A, B):
    """Optimal one-to-one matching between two sets of centres. Returns (col_ind, distances)."""
    C = pairwise_distances(A, B)
    r, c = linear_sum_assignment(C)
    return c, C[r, c]


# ----------------------------------------------------------------- outlier-robustness experiment
def outlier_experiment(X, k, frac, magnitude, n=2500, seed=42):
    """
    Fit both algorithms on clean data, then inject extreme points and RE-FIT STARTING FROM THE
    CLEAN CENTRES. The distance each centre travels is therefore caused by the outliers alone
    (not by random re-initialisation).
    """
    rng = np.random.default_rng(seed)
    base = X[rng.choice(len(X), size=min(n, len(X)), replace=False)]
    m = max(1, int(frac * len(base)))
    direction = np.abs(rng.normal(size=(m, X.shape[1])))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    dirty = np.vstack([base, direction * magnitude])          # outliers share one 'side' of the space

    km0 = KMeans(k, n_init=10, random_state=seed).fit(base)
    km1 = KMeans(k, init=km0.cluster_centers_, n_init=1, random_state=seed).fit(dirty)
    D0, D1 = pairwise_distances(base), pairwise_distances(dirty)
    _, m0, _ = kmedoids_fit(D0, k, seed, n_init=5)
    _, m1, _ = kmedoids_fit(D1, k, seed, init=m0)             # base rows keep the same indices
    return {"kmeans_shift": np.linalg.norm(km1.cluster_centers_ - km0.cluster_centers_, axis=1),
            "kmedoids_shift": np.linalg.norm(dirty[m1] - base[m0], axis=1),
            "kmeans_centres": (km0.cluster_centers_, km1.cluster_centers_),
            "kmedoids_centres": (base[m0], dirty[m1]),
            "n_outliers": m, "n_total": len(dirty), "dirty": dirty, "base": base}
