"""Reviewer recomputation of the WP-19 description scores (independent code).

- embeds every text source with bge-base-en-v1.5 (cached to experiments/WP-19/review/emb.npz)
- user AUC via Mann-Whitney, with variants (drop near-identical, drop zero-vector pairs,
  common non-empty subset, per stratum, agent-disagreement pairs)
- paired differences with four resampling schemes: pairs iid (author's), image-connected
  components, stratified pairs, and agent-family-connected components; plus DeLong
- Holm correction over the paired comparisons made on the user's pairs
- kept@P90 with full dendrogram resolution vs the author's 0.02 grid, and a half-sampling
  (re-clustering) interval for differences, alongside the author's reweighting scheme

Usage: uv run python experiments/wp19/review/review_scores.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from scipy.stats import norm

S = Path("/home/linus/memes-revised/experiments/WP-04/sample-001")
W19 = Path("/home/linus/memes-revised/experiments/WP-19")
OUT = W19 / "review"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(12345)

lab = pd.read_parquet(S / "labels.parquet")
ids = lab.post_id.tolist()
ix = {p: i for i, p in enumerate(ids)}
fam = lab.family_id.to_numpy()
pairs = pd.read_csv(S / "user_check/pairs_scored.csv")
pairs = pairs[pairs.family.isin(["yes", "no"])].reset_index(drop=True)
y = (pairs.family == "yes").to_numpy()
A = np.array([ix[a] for a in pairs.a]); B = np.array([ix[b] for b in pairs.b])


# ---------------------------------------------------------------- texts
def jl(p):
    return {d["id"]: d for d in json.loads(Path(p).read_text())}


def desc_text(d):
    if not d or d.get("error"):
        return ""
    r = d.get("referents") or []
    r = [r] if isinstance(r, str) else r
    t = "; ".join(map(str, r)) + ". " + str(d.get("premise") or "")
    return t.strip(" .")


def trans(d):
    return "" if (not d or d.get("error")) else str(d.get("text") or "").strip()


ocr = json.loads((S / "ocr.json").read_text())
src = {"opus": jl(S / "stage1/descriptions.json"), "8b": jl(W19 / "descriptions_qwen3vl8b.json"),
       "8bfp8": jl(W19 / "descriptions_qwen3vl8bfp8.json"), "4b": jl(W19 / "descriptions_qwen3vl4b.json"),
       "v2": jl(W19 / "descriptions_qwen3vl8bfp8_v2.json")}
texts = {"ocr": [(ocr[i].get("text") or "").strip() for i in ids]}
for k, dd in src.items():
    texts[f"{k} desc"] = [desc_text(dd.get(i)) for i in ids]
    texts[f"{k} desc+trans"] = [(desc_text(dd.get(i)) + " " + trans(dd.get(i))).strip() for i in ids]

cache = OUT / "emb.npz"
if cache.exists():
    E = dict(np.load(cache))
else:
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cpu")
    E = {}
    for k, tt in texts.items():
        e = st.encode([t or " " for t in tt], batch_size=64, normalize_embeddings=True).astype(np.float64)
        e[[t == "" for t in tt]] = 0
        E[k] = e
    np.savez_compressed(cache, **E)
emb_ids = json.loads((S / "ids.json").read_text()); pos = {p: i for i, p in enumerate(emb_ids)}
rows = [pos[i] for i in ids]
for k, fn in (("image only", "embeddings_p_vlm_only.npy"), ("concat pipeline", "embeddings_p_img_ocr.npy")):
    X = np.load(S / fn)[rows].astype(np.float64)
    E[k] = X / np.linalg.norm(X, axis=1, keepdims=True)
empty = {k: (np.linalg.norm(v, axis=1) == 0) for k, v in E.items()}

usim = {k: np.einsum("ij,ij->i", v[A], v[B]) for k, v in E.items()}
zero_pair = {k: empty[k][A] | empty[k][B] for k in E}


def auc(yy, s):
    """Mann-Whitney AUC, ties count half."""
    pos_, neg = s[yy], s[~yy]
    if len(pos_) == 0 or len(neg) == 0:
        return np.nan
    d = pos_[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


# ---------------------------------------------------------------- user AUC variants
near = pairs.near_identical.to_numpy()
agent_same = pairs.agentA_family.to_numpy()
disagree = agent_same != y
common_nonempty = ~np.any([zero_pair[k] for k in E], axis=0)
user = {}
for k in E:
    s = usim[k]
    user[k] = {"auc": auc(y, s), "auc_no_near_identical": auc(y[~near], s[~near]),
               "n_zero_pairs": int(zero_pair[k].sum()),
               "zero_pairs_yes_no": [int((zero_pair[k] & y).sum()), int((zero_pair[k] & ~y).sum())],
               "auc_drop_zero_pairs": auc(y[~zero_pair[k]], s[~zero_pair[k]]),
               "auc_common_nonempty_subset": auc(y[common_nonempty], s[common_nonempty]),
               "auc_vs_agent_label_on_same_pairs": auc(agent_same, s),
               "auc_same_vs_hardtpl_strata": auc(y[pairs.stratum.isin(["same", "hard_tpl"])],
                                                 s[pairs.stratum.isin(["same", "hard_tpl"])]),
               # only pairs where the user and the agent labels disagree, vs all user-"no" / user-"yes"
               "mean_rank_of_user_yes_agent_no": float(np.mean([(s[~y] < v).mean() for v in s[y & ~agent_same]])),
               "mean_rank_of_user_no_agent_yes": float(np.mean([(s[y] > v).mean() for v in s[~y & agent_same]])),
               }
meta = {"n_pairs": int(len(y)), "n_yes": int(y.sum()), "n_near_identical": int(near.sum()),
        "near_identical_yes_no": [int((near & y).sum()), int((near & ~y).sum())],
        "n_common_nonempty": int(common_nonempty.sum()), "n_disagree_user_agent": int(disagree.sum()),
        "user_vs_agentA_auc": auc(y, agent_same.astype(float)),
        "strata": pd.crosstab(pairs.stratum, pairs.family).to_dict()}

# ---------------------------------------------------------------- resampling schemes for pairs
n = len(y)


def comp_labels(nodes_a, nodes_b):
    m = max(nodes_a.max(), nodes_b.max()) + 1
    g = coo_matrix((np.ones(n), (nodes_a, nodes_b)), shape=(m, m))
    _, lab_ = connected_components(g, directed=False)
    _, c = np.unique(lab_[nodes_a], return_inverse=True)
    return c


img_comp = comp_labels(A, B)
_, fcode = np.unique(fam, return_inverse=True)
fam_comp = comp_labels(fcode[A], fcode[B])
meta["n_image_components"] = int(img_comp.max() + 1)
meta["n_family_components"] = int(fam_comp.max() + 1)
meta["largest_family_component_pairs"] = int(np.bincount(fam_comp).max())
strata = pairs.stratum.to_numpy()


def draw(scheme):
    if scheme == "pairs":
        return rng.integers(0, n, n)
    if scheme == "stratified":
        return np.concatenate([rng.choice(np.where(strata == s)[0], (strata == s).sum()) for s in np.unique(strata)])
    comp = img_comp if scheme == "image_components" else fam_comp
    nc = comp.max() + 1
    members = [np.where(comp == c)[0] for c in range(nc)]
    pick = rng.integers(0, nc, nc)
    return np.concatenate([members[c] for c in pick])


def delong(yy, s1, s2):
    P, N = np.where(yy)[0], np.where(~yy)[0]

    def comps(s):
        d = s[P][:, None] - s[N][None, :]
        psi = (d > 0) + 0.5 * (d == 0)
        return psi.mean(1), psi.mean(0), psi.mean()
    v1, w1, a1 = comps(s1); v2, w2, a2 = comps(s2)
    sv = np.cov(np.vstack([v1, v2])); sw = np.cov(np.vstack([w1, w2]))
    var = (sv[0, 0] + sv[1, 1] - 2 * sv[0, 1]) / len(P) + (sw[0, 0] + sw[1, 1] - 2 * sw[0, 1]) / len(N)
    z = (a1 - a2) / np.sqrt(var)
    return float(2 * norm.sf(abs(z)))


COMPARISONS = [  # every paired comparison made on the user's pairs in the record
    ("ocr", "concat pipeline"), ("ocr", "image only"),
    ("8b desc", "ocr"), ("opus desc", "8b desc"), ("8b desc+trans", "ocr"), ("opus desc", "8b desc+trans"),
    ("8b trans", "ocr"),
    ("v2 desc", "8bfp8 desc"), ("v2 desc+trans", "8bfp8 desc+trans"), ("v2 desc", "ocr"), ("opus desc", "v2 desc"),
    ("8b desc", "8bfp8 desc"), ("8bfp8 desc", "ocr"), ("8bfp8 desc+trans", "ocr"),
]
# the 8B transcription alone
for k, dd in (("8b trans", src["8b"]),):
    pass
NB = 4000
schemes = ["pairs", "image_components", "stratified", "family_components"]
draws = {sc: [draw(sc) for _ in range(NB)] for sc in schemes}


def need_trans():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("BAAI/bge-base-en-v1.5", device="cpu")


if "8b trans" not in E:
    tt = [trans(src["8b"].get(i)) for i in ids]
    st_ = need_trans()
    e = st_.encode([t or " " for t in tt], batch_size=64, normalize_embeddings=True).astype(np.float64)
    e[[t == "" for t in tt]] = 0
    E["8b trans"] = e
    usim["8b trans"] = np.einsum("ij,ij->i", e[A], e[B])
    zero_pair["8b trans"] = (np.linalg.norm(e, axis=1) == 0)[A] | (np.linalg.norm(e, axis=1) == 0)[B]
    user["8b trans"] = {"auc": auc(y, usim["8b trans"])}

paired = {}
for a, b in COMPARISONS:
    d0 = auc(y, usim[a]) - auc(y, usim[b])
    r = {"point": round(d0, 4)}
    for sc in schemes:
        ds = []
        for k in draws[sc]:
            yy = y[k]
            if 0 < yy.sum() < len(yy):
                ds.append(auc(yy, usim[a][k]) - auc(yy, usim[b][k]))
        ds = np.array(ds)
        p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
        r[sc] = {"ci95": np.round(np.percentile(ds, [2.5, 97.5]), 4).tolist(), "p_boot": round(float(min(p, 1)), 4)}
    r["delong_p"] = round(delong(y, usim[a], usim[b]), 4)
    keep = ~(zero_pair[a] | zero_pair[b])
    r["point_drop_zero_pairs"] = round(auc(y[keep], usim[a][keep]) - auc(y[keep], usim[b][keep]), 4)
    r["point_drop_near_identical"] = round(auc(y[~near], usim[a][~near]) - auc(y[~near], usim[b][~near]), 4)
    r["point_common_nonempty"] = round(auc(y[common_nonempty], usim[a][common_nonempty])
                                       - auc(y[common_nonempty], usim[b][common_nonempty]), 4)
    # bootstrap with near-identical dropped, image components
    sub = np.where(~near)[0]
    ds = []
    for k in draws["image_components"]:
        k = k[~near[k]]
        if 0 < y[k].sum() < len(k):
            ds.append(auc(y[k], usim[a][k]) - auc(y[k], usim[b][k]))
    r["no_near_identical_image_components_ci95"] = np.round(np.percentile(ds, [2.5, 97.5]), 4).tolist()
    paired[f"{a} minus {b}"] = r


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(1, run)
    return adj


recorded = [f"{a} minus {b}" for a, b in COMPARISONS[:11]]  # the 11 in the record
for sc in ["pairs", "image_components", "delong"]:
    ps = np.array([paired[k][sc]["p_boot"] if sc != "delong" else paired[k]["delong_p"] for k in recorded])
    for k, v in zip(recorded, holm(ps)):
        paired[k][f"holm11_{sc}"] = round(float(v), 4)


# ---------------------------------------------------------------- kept@P90
iu = np.triu_indices(len(ids), 1)
fsize = np.bincount(fcode)[fcode]
in_fam = fsize >= 2


def bcubed(cl, fc, fs):
    key = fc.astype(np.int64) * (cl.max() + 1) + cl
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    joint = cnt[inv]
    _, ci = np.unique(cl, return_inverse=True)
    prec = joint / np.bincount(ci)[ci]
    kept = (joint - 1) / np.maximum(fs - 1, 1)
    return prec, kept


def curve(X, sel=None, heights="all"):
    sel = np.arange(len(ids)) if sel is None else sel
    Xs = X[sel]; Sm = Xs @ Xs.T
    D = np.clip(1 - Sm, 0, 2)
    Z = linkage(D[np.triu_indices(len(sel), 1)], method="average")
    _, fc = np.unique(fam[sel], return_inverse=True); fs = np.bincount(fc)[fc]; inf = fs >= 2
    hs = np.unique(np.r_[0.0, Z[:, 2]]) if isinstance(heights, str) else heights
    P, K = [], []
    for t in hs:
        cl = fcluster(Z, t=t, criterion="distance")
        p, k = bcubed(cl, fc, fs)
        P.append(p.mean()); K.append(k[inf].mean())
    return np.array(hs), np.array(P), np.array(K)


def kept_at(P, K, target=0.9, interp=True):
    ok = np.where(P >= target)[0]
    if len(ok) == 0:
        return np.nan
    i = ok.max()
    if not interp or i == len(P) - 1 or P[i] == P[i + 1]:
        return float(K[i])
    t = (P[i] - target) / (P[i] - P[i + 1])
    return float(K[i] + t * (K[i + 1] - K[i]))


GRID = np.round(np.arange(0.04, 0.90, 0.02), 3)
KEPT_REPS = ["image only", "concat pipeline", "ocr", "8b desc", "8bfp8 desc", "4b desc", "v2 desc",
             "8b desc+trans", "8bfp8 desc+trans", "v2 desc+trans", "opus desc"]
kept = {}
nonempty_all = ~np.any([empty[k] for k in KEPT_REPS], axis=0)
for k in KEPT_REPS:
    hg, Pg, Kg = curve(E[k], heights=GRID)
    ha, Pa, Ka = curve(E[k])
    hc, Pc, Kc = curve(E[k], sel=np.where(nonempty_all)[0])
    kept[k] = {"grid_interp": kept_at(Pg, Kg), "grid_precision_at_finest": float(Pg[0]),
               "grid_precision_monotone": bool(np.all(np.diff(Pg) <= 1e-12)),
               "full_resolution_step": kept_at(Pa, Ka, interp=False),
               "full_resolution_interp": kept_at(Pa, Ka),
               "height_at_p90_full": float(ha[np.where(Pa >= 0.9)[0].max()]),
               "kept_at_p85_grid": kept_at(Pg, Kg, 0.85), "kept_at_p95_grid": kept_at(Pg, Kg, 0.95),
               "common_nonempty_subset_grid": kept_at(Pc, Kc), "n_empty": int(empty[k].sum())}
meta["n_common_nonempty_images_for_kept"] = int(nonempty_all.sum())

# differences: author-style reweighting vs half-sampling with re-clustering
KDIFFS = [("8b desc", "ocr"), ("8bfp8 desc", "8b desc"), ("v2 desc", "8bfp8 desc"),
          ("v2 desc+trans", "8bfp8 desc+trans"), ("opus desc", "8b desc"), ("ocr", "concat pipeline"),
          ("8b desc+trans", "ocr")]
pi_cache = {}
for k in {x for ab in KDIFFS for x in ab}:
    Xn = E[k]; D = np.clip(1 - Xn @ Xn.T, 0, 2); Z = linkage(D[iu], method="average")
    Pm, Km = [], []
    for t in GRID:
        cl = fcluster(Z, t=t, criterion="distance"); p, kk = bcubed(cl, fcode, fsize); Pm.append(p); Km.append(kk)
    pi_cache[k] = (np.array(Pm), np.array(Km))
ng = fcode.max() + 1
Wb = rng.multinomial(ng, np.ones(ng) / ng, size=1000)[:, fcode].astype(float)


def kept_w(k, w):
    Pm, Km = pi_cache[k]
    return kept_at((Pm * w).sum(1) / w.sum(), (Km * w * in_fam).sum(1) / (w * in_fam).sum())


NH = 200
halves = [np.sort(np.where(np.isin(fcode, rng.choice(ng, ng // 2, replace=False)))[0]) for _ in range(NH)]
half_cache: dict = {}


def kept_half(k, h):
    key = (k, h)
    if key not in half_cache:
        _, P, K = curve(E[k], sel=halves[h], heights=GRID)
        half_cache[key] = kept_at(P, K)
    return half_cache[key]


kdiff = {}
for a, b in KDIFFS:
    one = np.ones(len(ids))
    pt = kept_w(a, one) - kept_w(b, one)
    rw = np.array([kept_w(a, w) - kept_w(b, w) for w in Wb])
    hv = np.array([kept_half(a, h) - kept_half(b, h) for h in range(NH)])
    hv_c = pt + (hv - np.nanmean(hv))
    kdiff[f"{a} minus {b}"] = {"point": round(pt, 4),
                               "reweight_family_boot_ci95": np.round(np.nanpercentile(rw, [2.5, 97.5]), 4).tolist(),
                               "half_sample_recluster_ci95": np.round(np.nanpercentile(hv_c, [2.5, 97.5]), 4).tolist(),
                               "half_sample_mean_diff": round(float(np.nanmean(hv)), 4),
                               "sd_reweight": round(float(np.nanstd(rw)), 4), "sd_half": round(float(np.nanstd(hv)), 4)}

# pair AUC against agent labels (all 317k pairs), recomputed
sf = (fam[:, None] == fam[None, :])[iu]
from sklearn.metrics import roc_auc_score
pair_auc = {k: float(roc_auc_score(sf, (E[k] @ E[k].T)[iu])) for k in KEPT_REPS}

res = {"meta": meta, "user": user, "paired_user": paired, "kept": kept, "kept_diffs": kdiff, "pair_auc": pair_auc}
(OUT / "review_scores.json").write_text(json.dumps(res, indent=1, default=float))
pd.set_option("display.width", 250)
print(json.dumps(meta, indent=0, default=str))
print(pd.DataFrame(user).T.round(3).to_string())
for k, v in paired.items():
    print(k, json.dumps(v))
print(pd.DataFrame(kept).T.round(3).to_string())
for k, v in kdiff.items():
    print(k, v)
print(json.dumps(pair_auc, indent=0))
