"""
Lab Exercise 7 - K-Means vs K-Medoids | Ola customer segmentation (Streamlit)
Run:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import adjusted_rand_score, pairwise_distances

import clustering_core as cc

ACCENT, BG, CARD = "#C6F432", "#0B0F14", "#141A22"
PALETTE = ["#C6F432", "#36D1DC", "#FF6B6B", "#B388FF", "#FFB84D", "#4ADE80", "#F472B6", "#60A5FA", "#FACC15", "#94A3B8"]
KM_COLOR, MD_COLOR = "#C6F432", "#36D1DC"

st.set_page_config(page_title="Ola Customer Clustering", page_icon="🚖", layout="wide")

st.markdown(f"""
<style>
.block-container {{padding-top: 1.6rem; max-width: 1320px;}}
.hero {{background: linear-gradient(120deg, #1b2a12 0%, #0f1a24 55%, #101826 100%);
        border: 1px solid #263241; border-radius: 22px; padding: 30px 36px; margin-bottom: 18px;}}
.hero h1 {{margin:0; font-size: 2.2rem; letter-spacing:-.5px;}}
.hero h1 span {{color:{ACCENT};}}
.hero p {{margin:.5rem 0 0; color:#9fb0c3; font-size:1.02rem;}}
.pill {{display:inline-block; padding:3px 12px; border-radius:99px; background:#C6F4321a; color:{ACCENT};
        border:1px solid #C6F43255; font-size:.78rem; margin-right:8px; margin-top:12px;}}
.kpi {{background:{CARD}; border:1px solid #263241; border-radius:16px; padding:16px 18px;}}
.kpi .l {{color:#8ea0b5; font-size:.78rem; text-transform:uppercase; letter-spacing:.08em;}}
.kpi .v {{font-size:1.7rem; font-weight:700; margin-top:2px;}}
.kpi .s {{color:#8ea0b5; font-size:.8rem;}}
.note {{background:{CARD}; border-left:4px solid {ACCENT}; border-radius:10px; padding:14px 18px; margin:10px 0;}}
.warn {{background:#2a1f10; border-left:4px solid #FFB84D; border-radius:10px; padding:14px 18px; margin:10px 0;}}
h3 {{margin-top:.4rem;}}
div[data-baseweb="tab-list"] {{gap:6px;}}
button[data-baseweb="tab"] {{border-radius:10px 10px 0 0; padding:8px 16px;}}
</style>""", unsafe_allow_html=True)


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def style_fig(fig, h=430):
    fig.update_layout(template="plotly_dark", height=h, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.15))
    return fig


# ------------------------------------------------------------------ cached computation
@st.cache_data(show_spinner=False)
def load(src):
    return pd.read_csv(src)


@st.cache_data(show_spinner="Running K-Means sweep…")
def km_sweep(X, kmin, kmax, seed):
    return cc.kmeans_sweep(X, kmin, kmax, seed)


@st.cache_data(show_spinner="Running K-Medoids sweep (distance matrix)…")
def md_sweep(X, kmin, kmax, sample_n, seed):
    idx = np.random.default_rng(seed).choice(len(X), min(sample_n, len(X)), replace=False)
    Xs = X[idx]
    return cc.kmedoids_sweep(Xs, pairwise_distances(Xs), kmin, kmax, seed)


@st.cache_data(show_spinner="Fitting K-Means…")
def km_run(X, k, seed):
    return cc.kmeans_fit(X, k, seed)


@st.cache_data(show_spinner="Fitting K-Medoids…")
def md_run(X, k, sample_n, seed):
    return cc.run_kmedoids(X, k, sample_n, seed)


@st.cache_data(show_spinner=False)
def pca2d(X):
    pca, Z = cc.project_2d(X)
    return Z, pca.explained_variance_ratio_, pca.components_


@st.cache_data(show_spinner="Running outlier experiment…")
def outlier_exp(X, k, frac, mag, seed):
    return cc.outlier_experiment(X, k, frac, mag, seed=seed)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 🚖 Controls")
    default = Path(__file__).parent / "ola_customer_profiles.csv"
    up = st.file_uploader("Upload CSV (optional)", type="csv")
    src = up if up is not None else (default if default.exists() else None)
    if src is None:
        st.error("Place `ola_customer_profiles.csv` next to app.py or upload it."); st.stop()
    st.caption("Using: " + (up.name if up is not None else default.name))
    st.divider()
    kmin, kmax = st.slider("Range of k to test", 2, 12, (2, 10))
    seed = st.number_input("Random seed", 0, 9999, 42)
    sample_n = st.select_slider("K-Medoids sample size", [1000, 2000, 3000, 4000, 5000], 3000,
                                help="K-Medoids needs an n×n distance matrix, so it is fitted on a random sample "
                                     "and then every customer is assigned to the nearest medoid.")
    st.divider()
    mode = st.radio("Choose k by", ["Elbow (auto)", "Best Silhouette (auto)", "Manual"])

raw = load(src)
df, rep = cc.clean(raw)
X, scaler = cc.scale(df)
X = np.ascontiguousarray(X)

kms = km_sweep(X, kmin, kmax, seed)
mds = md_sweep(X, kmin, kmax, sample_n, seed)
elbow_km = cc.find_elbow(kms.k, kms["Inertia (WCSS)"])
elbow_md = cc.find_elbow(mds.k, mds["Total cost"])
best_sil_km = int(kms.loc[kms.Silhouette.idxmax(), "k"])
best_sil_md = int(mds.loc[mds.Silhouette.idxmax(), "k"])

with st.sidebar:
    if mode == "Manual":
        K = st.slider("Number of clusters (k)", kmin, kmax, min(max(elbow_km, kmin), kmax))
    elif mode.startswith("Elbow"):
        K = elbow_km
    else:
        K = best_sil_km
    st.success(f"Selected k = **{K}**")

# --- final fits at K
km_lab, km_cent, km_inertia, km_time = km_run(X, K, seed)
md_lab, md_idx, md_cost, md_time = md_run(X, K, sample_n, seed)
km_eval, md_eval = cc.evaluate(X, km_lab, seed), cc.evaluate(X, md_lab, seed)
Z, evr, comps = pca2d(X)
zcols = list(cc.FEATURES)
km_z = pd.DataFrame(km_cent, columns=zcols)
md_z = pd.DataFrame(X[md_idx], columns=zcols)
km_prof = cc.profile(df, km_lab, km_z)
md_prof = cc.profile(df, md_lab, md_z)

# ------------------------------------------------------------------ hero
st.markdown(f"""
<div class="hero"><h1>🚖 Ola Customer <span>Segmentation</span></h1>
<p>K-Means vs K-Medoids · optimum-k selection · cluster quality & outlier robustness</p>
<span class="pill">MAI511-2 · Advanced Machine Learning</span><span class="pill">Lab Exercise 7</span>
<span class="pill">{len(df):,} customers · {len(cc.FEATURES)} features</span></div>""", unsafe_allow_html=True)

tabs = st.tabs(["📦 Data & Preprocessing", "📉 K-Means", "🎯 K-Medoids", "⚖️ Comparison",
                "🧪 Outlier Study", "📝 Interpretation & Conclusion"])

# ================================================================== TAB 1
with tabs[0]:
    c = st.columns(4)
    kpi(c[0], "Rows", f"{rep['rows_after']:,}", f"{rep['removed']} removed in cleaning")
    kpi(c[1], "Clustering features", len(cc.FEATURES), "numeric, standardised")
    kpi(c[2], "Missing cells", rep["missing_cells"], f"{rep['duplicates']} duplicate rows")
    kpi(c[3], "Class label", "None", "unsupervised dataset")
    st.markdown("### Dataset description")
    st.markdown(f"""<div class="note">Each row is an Ola customer profile. <b>Used for clustering:</b>
    {', '.join(f'<code>{f}</code>' for f in cc.FEATURES)}.<br>
    <b>Excluded:</b> <code>Customer ID</code> (identifier), <code>Ride Values Imputed</code> (data-quality flag) and the
    categorical columns (vehicle type, locations, payment method) – these are used only afterwards to <i>describe</i> clusters.
    There is no target/class label in this dataset, so nothing needed to be dropped for that purpose.<br>
    <b>Scaling:</b> StandardScaler (mean 0, std 1) because both algorithms are distance-based and
    Booking Value (₹0–2000) would otherwise swamp ratings (0–5).</div>""", unsafe_allow_html=True)
    a, b = st.columns([3, 2])
    with a:
        st.markdown("##### Raw data preview")
        st.dataframe(raw.head(12), width="stretch", hide_index=True)
        st.markdown("##### Summary statistics")
        st.dataframe(df[cc.FEATURES].describe().T.round(2), width="stretch")
    with b:
        st.markdown("##### Outlier check (IQR rule)")
        st.dataframe(cc.iqr_outliers(df).round(2), width="stretch", hide_index=True)
        corr = df[cc.FEATURES].corr().round(2)
        f = px.imshow(corr, text_auto=True, color_continuous_scale="Tealgrn", zmin=-1, zmax=1, title="Feature correlation")
        st.plotly_chart(style_fig(f, 380), width="stretch")
    st.markdown("##### Feature distributions (before scaling)")
    long = df[cc.FEATURES].sample(min(8000, len(df)), random_state=0).melt(var_name="Feature")
    f = px.histogram(long, x="value", facet_col="Feature", facet_col_wrap=3, nbins=30,
                     color_discrete_sequence=[ACCENT])
    f.update_xaxes(matches=None, title=""); f.update_yaxes(matches=None, title="")
    st.plotly_chart(style_fig(f, 520), width="stretch")
    if iq := cc.iqr_outliers(df)["Outliers"].sum() == 0:
        st.markdown('<div class="note">✅ <b>No statistical outliers</b> were found and the features are almost perfectly '
                    'uncorrelated and close to uniform. This matters later: the clusters will be weakly separated, and the '
                    '<b>Outlier Study</b> tab therefore injects artificial outliers to demonstrate the centroid/medoid difference.</div>',
                    unsafe_allow_html=True)


def scatter_clusters(labels, centres_z, symbol_name, color, title, n=6000):
    rng = np.random.default_rng(1)
    idx = rng.choice(len(Z), min(n, len(Z)), replace=False)
    fig = go.Figure()
    for j in range(K):
        m = idx[labels[idx] == j]
        fig.add_trace(go.Scattergl(x=Z[m, 0], y=Z[m, 1], mode="markers", name=f"Cluster {j}",
                                   marker=dict(size=5, color=PALETTE[j % 10], opacity=.55)))
    P = ((centres_z - X.mean(axis=0)) @ comps.T)
    fig.add_trace(go.Scatter(x=P[:, 0], y=P[:, 1], mode="markers+text", name=symbol_name,
                             text=[f"C{j}" for j in range(K)], textposition="top center",
                             marker=dict(size=20, symbol="star", color="white", line=dict(width=2, color="black"))))
    fig.update_layout(title=title, xaxis_title=f"PC1 ({evr[0]*100:.1f}% var)", yaxis_title=f"PC2 ({evr[1]*100:.1f}% var)")
    return style_fig(fig, 520)


def sweep_charts(sw, curve_col, curve_name, elbow, best_sil, color):
    a, b = st.columns(2)
    f = go.Figure(go.Scatter(x=sw.k, y=sw[curve_col], mode="lines+markers", line=dict(color=color, width=3)))
    f.add_vline(x=elbow, line_dash="dash", line_color="white", annotation_text=f"elbow k={elbow}")
    f.update_layout(title=f"Elbow method – {curve_name}", xaxis_title="k", yaxis_title=curve_name)
    a.plotly_chart(style_fig(f, 380), width="stretch")
    f = go.Figure(go.Bar(x=sw.k, y=sw.Silhouette, marker_color=[color if k == best_sil else "#3a4757" for k in sw.k]))
    f.update_layout(title=f"Silhouette score by k (best k={best_sil})", xaxis_title="k", yaxis_title="Silhouette")
    b.plotly_chart(style_fig(f, 380), width="stretch")


def sil_note(v):
    verdict = ("weak / artificial structure" if v < .25 else "reasonable structure" if v < .5 else "strong structure")
    return f'<div class="warn">Silhouette values around <b>{v:.2f}</b> indicate <b>{verdict}</b> (rule of thumb: &lt;0.25 weak, 0.25–0.5 fair, &gt;0.5 strong).</div>'


def real_units_centres(z):  # standardised -> original units
    return pd.DataFrame(scaler.inverse_transform(z), columns=cc.FEATURES).round(2)


# ================================================================== TAB 2  K-MEANS
with tabs[1]:
    st.markdown("### Optimum k for K-Means")
    sweep_charts(kms, "Inertia (WCSS)", "Inertia (WCSS)", elbow_km, best_sil_km, KM_COLOR)
    st.markdown(f'<div class="note"><b>Elbow</b> (max distance to the end-to-end line) → <b>k = {elbow_km}</b>. '
                f'<b>Silhouette</b> peaks at <b>k = {best_sil_km}</b> ({kms.Silhouette.max():.3f}). '
                f'Selected k = <b>{K}</b> (silhouette there: {kms.set_index("k").Silhouette.get(K, np.nan):.3f}).</div>',
                unsafe_allow_html=True)
    st.markdown(sil_note(kms.Silhouette.max()), unsafe_allow_html=True)
    with st.expander("Full metric table for every k"):
        st.dataframe(kms.round(3), width="stretch", hide_index=True)
    st.markdown(f"### K-Means clusters (k = {K})")
    st.plotly_chart(scatter_clusters(km_lab, km_cent, "Centroids", KM_COLOR, "K-Means on PCA projection"), width="stretch")
    st.markdown("### Centroids (original units) & cluster profiles")
    st.caption("A centroid is the *mean* of its cluster – it need not correspond to any real customer.")
    st.dataframe(km_prof, width="stretch")
    z = km_z.copy(); z.index = [f"C{i}" for i in z.index]
    f = px.imshow(z.round(2), text_auto=True, aspect="auto", color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
                  title="Centroids in standardised units (z-scores)")
    st.plotly_chart(style_fig(f, 140 + 55 * K), width="stretch")

# ================================================================== TAB 3  K-MEDOIDS
with tabs[2]:
    st.markdown("### Optimum k for K-Medoids")
    sweep_charts(mds, "Total cost", "Total cost (Σ distance to medoid)", elbow_md, best_sil_md, MD_COLOR)
    st.markdown(f'<div class="note">Evaluated on a random sample of <b>{sample_n:,}</b> customers. '
                f'<b>Elbow of total cost</b> → k = <b>{elbow_md}</b>; <b>Silhouette</b> peaks at k = <b>{best_sil_md}</b> '
                f'({mds.Silhouette.max():.3f}). For a fair comparison the same k = <b>{K}</b> is used for both algorithms.</div>',
                unsafe_allow_html=True)
    with st.expander("Full metric table for every k"):
        st.dataframe(mds.round(3), width="stretch", hide_index=True)
    st.markdown(f"### K-Medoids clusters (k = {K})")
    st.plotly_chart(scatter_clusters(md_lab, X[md_idx], "Medoids", MD_COLOR, "K-Medoids on PCA projection"), width="stretch")
    st.markdown("### Medoids – real customers")
    st.caption("A medoid is an *actual customer* chosen as the most central member of its cluster.")
    med_tbl = df.loc[md_idx, ["Customer ID"] + cc.FEATURES + ["Vehicle Type", "Payment Method"]].copy()
    med_tbl.insert(0, "Cluster", range(K))
    st.dataframe(med_tbl.set_index("Cluster"), width="stretch")
    st.markdown("### Cluster profiles")
    st.dataframe(md_prof, width="stretch")

# ================================================================== TAB 4  COMPARISON
with tabs[3]:
    st.markdown(f"### Head-to-head at k = {K}")
    st.caption("Both algorithms are scored on the **same full dataset** with the same silhouette sample.")
    comp = pd.DataFrame({"K-Means": km_eval, "K-Medoids": md_eval}).T
    comp["Runtime (s)"] = [km_time, md_time]
    comp["Distance metric"] = ["Euclidean (squared)", "Euclidean"]
    better = {"Silhouette": "max", "Davies-Bouldin": "min", "Calinski-Harabasz": "max"}
    wins = {"K-Means": 0, "K-Medoids": 0}
    for m, d in better.items():
        w = comp[m].idxmax() if d == "max" else comp[m].idxmin()
        wins[w] += 1
    st.dataframe(comp.style.format({"Silhouette": "{:.4f}", "Davies-Bouldin": "{:.4f}",
                                    "Calinski-Harabasz": "{:,.1f}", "Runtime (s)": "{:.2f}"})
                 .highlight_max(subset=["Silhouette", "Calinski-Harabasz"], color="#2d4a12")
                 .highlight_min(subset=["Davies-Bouldin"], color="#2d4a12"), width="stretch")
    c = st.columns(3)
    for col, (m, arrow) in zip(c, [("Silhouette", "↑ higher is better"), ("Davies-Bouldin", "↓ lower is better"),
                                   ("Calinski-Harabasz", "↑ higher is better")]):
        f = go.Figure(go.Bar(x=["K-Means", "K-Medoids"], y=[km_eval[m], md_eval[m]],
                             marker_color=[KM_COLOR, MD_COLOR], text=[f"{km_eval[m]:.3f}", f"{md_eval[m]:.3f}"],
                             textposition="outside"))
        f.update_layout(title=f"{m}  ({arrow})")
        col.plotly_chart(style_fig(f, 340), width="stretch")

    st.markdown("### Centroids vs medoids")
    order, dist = cc.match_centres(km_cent, X[md_idx])
    cm = pd.DataFrame({"K-Means cluster": range(K), "Closest K-Medoids cluster": order, "Distance (z-units)": dist.round(3)})
    a, b = st.columns([2, 3])
    a.dataframe(cm, width="stretch", hide_index=True)
    ari = adjusted_rand_score(km_lab, md_lab)
    a.markdown(f'<div class="note"><b>Adjusted Rand Index</b> between the two partitions: <b>{ari:.3f}</b> '
               f'(1 = identical, 0 = random agreement).</div>', unsafe_allow_html=True)
    sizes = pd.concat([pd.Series(np.bincount(km_lab, minlength=K), name="K-Means"),
                       pd.Series(np.bincount(md_lab, minlength=K), name="K-Medoids")], axis=1)
    sizes["Cluster"] = [f"#{i}" for i in range(K)]
    f = px.bar(sizes.melt(id_vars="Cluster", var_name="Algorithm", value_name="Customers"), x="Cluster", y="Customers",
               color="Algorithm", barmode="group", color_discrete_map={"K-Means": KM_COLOR, "K-Medoids": MD_COLOR},
               title="Cluster sizes (cluster ids are arbitrary per algorithm)")
    b.plotly_chart(style_fig(f, 330), width="stretch")
    st.markdown("""<div class="note"><b>Centroid vs medoid.</b> A centroid is the arithmetic mean of the members – it minimises
    squared Euclidean distance, can lie in an empty region, and is dragged by extreme values. A medoid is an actual data point that
    minimises the sum of (non-squared) distances to the other members – it is always a real, explainable customer and barely
    reacts to extreme values. K-Medoids also works with any distance, but costs O(n²) memory/time, which is why it was fitted on a sample.</div>""",
                unsafe_allow_html=True)

# ================================================================== TAB 5  OUTLIER STUDY
with tabs[4]:
    st.markdown("### How do outliers affect centroids vs medoids?")
    st.markdown("The real dataset has no outliers, so we **inject** some into a 2,500-customer subsample. Both algorithms are "
                "fitted on clean data first, then re-fitted on the contaminated data *starting from the clean centres* – so any "
                "movement is caused by the outliers alone.")
    a, b = st.columns(2)
    frac = a.slider("Share of outliers (%)", 1, 10, 3) / 100
    mag = b.slider("Outlier distance from the mean (std units)", 4, 15, 8)
    ex = outlier_exp(X, K, frac, mag, seed)
    km_s, md_s = ex["kmeans_shift"], ex["kmedoids_shift"]
    c = st.columns(4)
    kpi(c[0], "Outliers injected", ex["n_outliers"], f"of {ex['n_total']:,} points")
    kpi(c[1], "K-Means mean centre shift", f"{km_s.mean():.2f}", f"max {km_s.max():.2f} z-units")
    kpi(c[2], "K-Medoids mean centre shift", f"{md_s.mean():.2f}", f"max {md_s.max():.2f} z-units")
    kpi(c[3], "Robustness gain", "∞" if md_s.mean() == 0 else f"{km_s.mean()/md_s.mean():.1f}×", "less movement with medoids")
    shift = pd.DataFrame({"Cluster": [f"#{i}" for i in range(K)] * 2, "Shift": np.r_[km_s, md_s],
                          "Algorithm": ["K-Means"] * K + ["K-Medoids"] * K})
    f = px.bar(shift, x="Cluster", y="Shift", color="Algorithm", barmode="group", title="Distance each centre moved after adding outliers",
               color_discrete_map={"K-Means": KM_COLOR, "K-Medoids": MD_COLOR})
    st.plotly_chart(style_fig(f, 380), width="stretch")
    pca_c = lambda A: (A - X.mean(axis=0)) @ comps.T
    P = pca_c(ex["dirty"]); n0 = len(ex["base"])
    f = go.Figure()
    f.add_trace(go.Scattergl(x=P[:n0, 0], y=P[:n0, 1], mode="markers", name="Customers", marker=dict(size=4, color="#4b5a6b", opacity=.5)))
    f.add_trace(go.Scatter(x=P[n0:, 0], y=P[n0:, 1], mode="markers", name="Injected outliers", marker=dict(size=8, color="#FF6B6B", symbol="x")))
    for nm, (a0, a1), col in [("K-Means", ex["kmeans_centres"], KM_COLOR), ("K-Medoids", ex["kmedoids_centres"], MD_COLOR)]:
        p0, p1 = pca_c(a0), pca_c(a1)
        f.add_trace(go.Scatter(x=p0[:, 0], y=p0[:, 1], mode="markers", name=f"{nm} (clean)",
                               marker=dict(size=15, color=col, symbol="star", line=dict(width=1.5, color="black"))))
        f.add_trace(go.Scatter(x=p1[:, 0], y=p1[:, 1], mode="markers", name=f"{nm} (with outliers)",
                               marker=dict(size=15, color=col, symbol="star-open", line=dict(width=2))))
    f.update_layout(title="Centres before (filled) and after (hollow) contamination", xaxis_title="PC1", yaxis_title="PC2")
    st.plotly_chart(style_fig(f, 520), width="stretch")
    st.markdown('<div class="note">Because the mean uses every point equally, a few far-away points pull K-Means centroids (and can even '
                'capture a whole centroid). A medoid is chosen by <i>rank</i> of distances among real members, so it only changes if the '
                'outliers actually change which member is most central.</div>', unsafe_allow_html=True)

# ================================================================== TAB 6  CONCLUSION
with tabs[5]:
    st.markdown(f"### Cluster characteristics (k = {K})")
    a, b = st.columns(2)
    for col, name, prof, color in [(a, "K-Means", km_prof, KM_COLOR), (b, "K-Medoids", md_prof, MD_COLOR)]:
        col.markdown(f"##### {name}")
        for i, r in prof.iterrows():
            col.markdown(f'<div class="note" style="border-left-color:{PALETTE[i % 10]}"><b>Cluster {i}</b> · {r["Customers"]:,} customers '
                         f'({r["Share %"]}%)<br>{r["Profile"]}<br><span style="color:#8ea0b5">Avg booking ₹{r["Booking Value"]:.0f} · '
                         f'{r["Ride Distance"]:.1f} km · ratings D {r["Driver Ratings"]:.1f} / C {r["Customer Rating"]:.1f} · '
                         f'top vehicle: {r["Top Vehicle Type"]}</span></div>', unsafe_allow_html=True)

    st.markdown("### Justification of k")
    st.markdown(f"""<div class="note">
    • Elbow (K-Means inertia) → k = <b>{elbow_km}</b>; Elbow (K-Medoids cost) → k = <b>{elbow_md}</b>.<br>
    • Best silhouette: K-Means k = <b>{best_sil_km}</b> ({kms.Silhouette.max():.3f}); K-Medoids k = <b>{best_sil_md}</b> ({mds.Silhouette.max():.3f}).<br>
    • Silhouette is almost flat across k (range {kms.Silhouette.min():.3f}–{kms.Silhouette.max():.3f}), so it cannot discriminate strongly; the Davies-Bouldin index
      keeps improving as k grows. The elbow is therefore the primary criterion, balanced against business usability
      (a handful of segments is actionable; 10 is not). <b>Chosen k = {K}.</b></div>""", unsafe_allow_html=True)

    st.markdown("### Which algorithm is more suitable?")
    winner = max(wins, key=wins.get)
    wl = ", ".join(m for m, d in better.items()
                   if (comp[m].idxmax() if d == "max" else comp[m].idxmin()) == winner)
    st.markdown(f"""<div class="note">
    <b>Metrics:</b> {winner} wins {wins[winner]} of 3 indices ({wl}). Silhouette K-Means {km_eval['Silhouette']:.3f} vs K-Medoids {md_eval['Silhouette']:.3f};
    Davies-Bouldin {km_eval['Davies-Bouldin']:.3f} vs {md_eval['Davies-Bouldin']:.3f}; Calinski-Harabasz {km_eval['Calinski-Harabasz']:,.0f} vs {md_eval['Calinski-Harabasz']:,.0f}.
    These indices favour compact, mean-centred clusters, so <b>K-Means has a built-in advantage</b> on them (same objective as CH).<br><br>
    <b>Scalability:</b> K-Means took {km_time:.2f}s on {len(df):,} rows; K-Medoids needs an n×n distance matrix and was fitted on {sample_n:,} points ({md_time:.2f}s).<br>
    <b>Robustness &amp; interpretability:</b> in the outlier study K-Medoids centres moved {md_s.mean():.2f} vs {km_s.mean():.2f} for K-Means, and every medoid is a real customer.<br><br>
    <b>Verdict:</b> for this dataset – {len(df):,} rows, no real outliers, numeric features – <b>{'K-Means is the more suitable choice' if winner == 'K-Means' else 'K-Medoids scores better on the indices, but K-Means is still cheaper and the gap should be weighed against that'}</b>
    ({'as good or better on the indices, far cheaper' if winner == 'K-Means' else 'see scores above'}). K-Medoids is preferable if the data were contaminated with outliers,
    if representative real examples are needed, or if a non-Euclidean distance (e.g. mixed numeric/categorical data) were required.</div>""",
                unsafe_allow_html=True)
    st.markdown(sil_note(max(km_eval["Silhouette"], md_eval["Silhouette"])), unsafe_allow_html=True)
    st.markdown('<div class="warn"><b>Honest caveat:</b> the features are nearly uniform and uncorrelated, so no algorithm finds sharply '
                'separated groups. The segments describe broad regions of the feature space rather than natural clusters – '
                'worth stating in your viva.</div>', unsafe_allow_html=True)
    st.download_button("⬇️ Download K-Means labels (CSV)", df.assign(KMeans_Cluster=km_lab, KMedoids_Cluster=md_lab)
                       .to_csv(index=False).encode(), "ola_clusters.csv", "text/csv")
