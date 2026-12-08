import json, math, numpy as np, pandas as pd, os
from collections import Counter
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"); OUT = os.path.join(D, "..", "results"); os.makedirs(f"{OUT}/figures", exist_ok=True)
q = pd.read_csv(f"{D}/queries.csv")
runs = json.load(open(f"{D}/runs.json"))
qrels = {k: {int(i): v for i, v in d.items()} for k, d in json.load(open(f"{D}/qrels.json")).items()}
prod = pd.read_csv(f"{D}/judge_products.csv").set_index("iid")
intents = {json.loads(l)["qid"]: json.loads(l) for l in open(f"{D}/intents.jsonl")}
SYSTEMS = ["Popularity", "BM25", "Dense", "Dense+Intent", "Full", "Full−Budget", "Full−Category"]
SEED = 42

def metrics_for(ranked, g, thr, k):
    rel = [1 if g.get(i, 0) >= thr else 0 for i in ranked[:k]]
    total = sum(1 for v in g.values() if v >= thr)
    gains = [(2 ** g.get(i, 0) - 1) for i in ranked[:k]]
    dcg = sum(x / math.log2(n + 2) for n, x in enumerate(gains))
    ideal = sorted([(2 ** v - 1) for v in g.values()], reverse=True)[:k]
    idcg = sum(x / math.log2(n + 2) for n, x in enumerate(ideal))
    first = next((n + 1 for n, x in enumerate(rel) if x), None)
    return {"P": sum(rel) / k, "R": sum(rel) / total if total else np.nan, "NDCG": dcg / idcg if idcg else np.nan, "RR": 1 / first if first else 0.0}

recs = []
for _, r in q.iterrows():
    g = qrels[r.qid]
    for level, thr in [("strict", 2), ("lenient", 1)]:
        if not any(v >= thr for v in g.values()):
            continue
        for s in SYSTEMS:
            row = {"qid": r.qid, "source": r.source, "complexity": r.complexity, "category": r.source_category, "level": level, "system": s}
            for k in (5, 10):
                m = metrics_for(runs[r.qid][s], g, thr, k)
                row[f"P@{k}"], row[f"R@{k}"], row[f"NDCG@{k}"] = m["P"], m["R"], m["NDCG"]
            row["MRR"] = metrics_for(runs[r.qid][s], g, thr, 10)["RR"]
            recs.append(row)
pq = pd.DataFrame(recs); pq.to_csv(f"{OUT}/per_query_metrics.csv", index=False)
MC = ["P@5", "P@10", "R@5", "R@10", "NDCG@5", "NDCG@10", "MRR"]
main = pq.groupby(["level", "system"])[MC].mean().reindex(SYSTEMS, level=1)
main["n"] = pq.groupby(["level", "system"]).size().reindex(main.index)
main.round(4).to_csv(f"{OUT}/metrics_main.csv")
cov = {lvl: int(len(q) - (pq[(pq.level == lvl) & (pq.system == "Full")]).shape[0]) for lvl in ["strict", "lenient"]}

def boot(x, n=2000):
    x = np.asarray(x); rs = np.random.default_rng(SEED); b = [rs.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
sig, cis = [], []
for lvl in ["strict", "lenient"]:
    d = pq[pq.level == lvl]
    piv = {m: d.pivot(index="qid", columns="system", values=m) for m in ["NDCG@10", "MRR", "P@10"]}
    for s in SYSTEMS:
        lo, hi = boot(piv["NDCG@10"][s].dropna()); cis.append({"level": lvl, "system": s, "mean": float(piv["NDCG@10"][s].mean()), "lo": lo, "hi": hi})
    for a, b in [("Full", "Dense"), ("Full", "BM25"), ("Full", "Dense+Intent"), ("Dense+Intent", "Dense"), ("Full", "Full−Budget"), ("Full", "Full−Category"), ("Dense", "BM25"), ("Full−Category", "Dense"), ("Full−Category", "BM25")]:
        for m in ["NDCG@10", "MRR", "P@10"]:
            x, y = piv[m][a], piv[m][b]; ok = x.notna() & y.notna(); diff = x[ok] - y[ok]
            p = wilcoxon(x[ok], y[ok], zero_method="zsplit").pvalue if (diff != 0).any() else 1.0
            sig.append({"level": lvl, "A": a, "B": b, "metric": m, "mean_A": x[ok].mean(), "mean_B": y[ok].mean(), "diff": diff.mean(),
                        "rel_pct": 100 * diff.mean() / y[ok].mean(), "wins": int((diff > 0).sum()), "ties": int((diff == 0).sum()), "losses": int((diff < 0).sum()), "p": p, "n": int(ok.sum())})
sig = pd.DataFrame(sig); sig.to_csv(f"{OUT}/significance.csv", index=False)
ci = pd.DataFrame(cis); ci.to_csv(f"{OUT}/ndcg10_ci.csv", index=False)
for col in ["source", "complexity", "category"]:
    t = pq.groupby(["level", col, "system"])[["NDCG@10", "MRR", "P@10", "R@10"]].mean(); t["n"] = pq.groupby(["level", col, "system"]).size()
    t.round(4).to_csv(f"{OUT}/breakdown_by_{col}.csv")

# complexity significance (strict NDCG@10 Full vs Dense / BM25)
cx_sig = []
for cx in ["simple", "use_case", "multi_constraint"]:
    d = pq[(pq.level == "strict") & (pq.complexity == cx)].pivot(index="qid", columns="system", values="NDCG@10")
    for b in ["Dense", "BM25"]:
        diff = d["Full"] - d[b]
        p = wilcoxon(d["Full"], d[b], zero_method="zsplit").pvalue if (diff != 0).any() else 1.0
        cx_sig.append({"complexity": cx, "vs": b, "n": len(d), "Full": d["Full"].mean(), "other": d[b].mean(), "p": p})
pd.DataFrame(cx_sig).to_csv(f"{OUT}/complexity_significance.csv", index=False)

# known-item (synthetic): rank of source product
syn = q[q.source == "synthetic"]
ki = []
for _, r in syn.iterrows():
    for s in SYSTEMS:
        lst = runs[r.qid][s]; i = int(r.source_iid); rk = lst.index(i) + 1 if i in lst else None
        ki.append({"qid": r.qid, "system": s, "cx": r.complexity, "hit5": rk is not None and rk <= 5, "hit10": rk is not None, "rr": 1 / rk if rk else 0.0})
ki = pd.DataFrame(ki); kim = ki.groupby("system")[["hit5", "hit10", "rr"]].mean().reindex(SYSTEMS); kim.round(4).to_csv(f"{OUT}/known_item.csv")

# intent category correctness split
syn = syn.assign(cat_ok=[intents[a].get("category") == b for a, b in zip(syn.qid, syn.source_category)])
split = []
for ok in [True, False]:
    ids = set(syn[syn.cat_ok == ok].qid)
    d = pq[(pq.level == "strict") & pq.qid.isin(ids)].groupby("system")["NDCG@10"].mean()
    k = ki[ki.qid.isin(ids)].groupby("system")["rr"].mean()
    for s in SYSTEMS:
        split.append({"category_correct": ok, "system": s, "n_queries": len(ids), "NDCG@10_strict": d.get(s, np.nan), "known_item_MRR": k.get(s)})
pd.DataFrame(split).to_csv(f"{OUT}/intent_category_split.csv", index=False)
wrong = syn[~syn.cat_ok][["qid", "query", "source_category"]].assign(pred=lambda x: [intents[a].get("category") for a in x.qid])
wrong.to_csv(f"{OUT}/category_mismatches.csv", index=False)

# budget compliance and category precision of top-10 (objective, from product metadata)
bc = []
for _, r in q.iterrows():
    it = intents[r.qid]; bmax = it.get("budget_max"); cat = it.get("category")
    for s in SYSTEMS:
        top = runs[r.qid][s][:10]; pr = prod.loc[top, "price"]
        row = {"qid": r.qid, "system": s, "has_budget": bmax is not None}
        if bmax is not None:
            known = pr.dropna(); row["within_budget_of_priced"] = float((known <= float(bmax)).mean()) if len(known) else np.nan
            row["within_budget_all"] = float((pr <= float(bmax)).sum() / 10)
        row["price_known"] = float(pr.notna().mean())
        if r.source == "synthetic":
            row["source_cat_match"] = float((prod.loc[top, "category"] == r.source_category).mean())
        bc.append(row)
bc = pd.DataFrame(bc)
bsum = bc[bc.has_budget].groupby("system")[["within_budget_of_priced", "within_budget_all", "price_known"]].mean().reindex(SYSTEMS)
csum = bc.dropna(subset=["source_cat_match"]).groupby("system")["source_cat_match"].mean().reindex(SYSTEMS)
pd.concat([bsum, csum], axis=1).round(4).to_csv(f"{OUT}/constraint_compliance.csv")

# judge sanity
src = [qrels[a].get(int(i), 0) for a, i in zip(syn.qid, syn.source_iid)]
allg = Counter(v for d in qrels.values() for v in d.values())
judge = {"mean_pool_size": float(np.mean([len(v) for v in qrels.values()])), "total_judgements": int(sum(len(v) for v in qrels.values())),
         "grade_distribution": {str(k): int(v) for k, v in sorted(allg.items())},
         "source_item_grades": {str(k): int(v) for k, v in sorted(Counter(src).items())},
         "source_relevant_pct_ge1": 100 * np.mean([x >= 1 for x in src]), "source_relevant_pct_eq2": 100 * np.mean([x == 2 for x in src]),
         "queries_without_strict_relevant": cov["strict"], "queries_without_lenient_relevant": cov["lenient"]}
json.dump(judge, open(f"{OUT}/judge_sanity.json", "w"), indent=1)

# ---------- figures ----------
plt.rcParams.update({"font.size": 10, "figure.dpi": 160, "font.family": "DejaVu Sans"})
COL = {"Popularity": "#B8B8B8", "BM25": "#7F96C8", "Dense": "#5DB89A", "Dense+Intent": "#E2C07A", "Full": "#EE7F55", "Full−Budget": "#D98BBE", "Full−Category": "#9CC75A"}
for lvl in ["strict", "lenient"]:
    d = ci[ci.level == lvl].set_index("system").reindex(SYSTEMS)
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.bar(d.index, d["mean"], yerr=[d["mean"] - d["lo"], d["hi"] - d["mean"]], color=[COL[s] for s in d.index], capsize=4)
    for i, v in enumerate(d["mean"]): ax.text(i, v + 0.03, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_ylabel("NDCG@10"); ax.set_ylim(0, 1); ax.set_title(f"NDCG@10 by system ({lvl} relevance), 95% bootstrap CI")
    ax.spines[["top", "right"]].set_visible(False); plt.xticks(rotation=15); plt.tight_layout(); plt.savefig(f"{OUT}/figures/fig_ndcg10_{lvl}.png"); plt.close()
d = pq[pq.level == "strict"].pivot_table(index="complexity", columns="system", values="NDCG@10").reindex(index=["simple", "use_case", "multi_constraint"], columns=["BM25", "Dense", "Dense+Intent", "Full", "Full−Category"])
ax = d.plot(kind="bar", figsize=(7.6, 3.6), color=[COL[c] for c in d.columns], width=0.8)
ax.set_ylabel("NDCG@10"); ax.set_xlabel(""); ax.set_title("NDCG@10 by query complexity (strict relevance)"); ax.set_xticklabels(["Simple", "Use case", "Multi-constraint"], rotation=0)
ax.legend(fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.33), frameon=False); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{OUT}/figures/fig_by_complexity.png"); plt.close()
d = pq[(pq.level == "strict") & (pq.source == "synthetic")].pivot_table(index="category", columns="system", values="NDCG@10").reindex(columns=["BM25", "Dense", "Full", "Full−Category"])
ax = d.plot(kind="barh", figsize=(7.6, 5.2), color=[COL[c] for c in d.columns], width=0.8)
ax.set_xlabel("NDCG@10"); ax.set_ylabel(""); ax.set_title("NDCG@10 by product category (synthetic queries, strict)"); ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{OUT}/figures/fig_by_category.png"); plt.close()
sp = pd.DataFrame(split); fig, axs = plt.subplots(1, 2, figsize=(8, 3.4), sharey=False)
for ax, m, tt in [(axs[0], "NDCG@10_strict", "NDCG@10 (strict)"), (axs[1], "known_item_MRR", "Known-item MRR")]:
    ss = ["BM25", "Dense", "Dense+Intent", "Full", "Full−Category"]; w = 0.38; x = np.arange(len(ss))
    a = sp[sp.category_correct].set_index("system").reindex(ss)[m]; b = sp[~sp.category_correct].set_index("system").reindex(ss)[m]
    ax.bar(x - w / 2, a, w, label=f"intent category correct (n={int(sp[sp.category_correct].n_queries.iloc[0])})", color="#5DB89A")
    ax.bar(x + w / 2, b, w, label=f"intent category wrong (n={int(sp[~sp.category_correct].n_queries.iloc[0])})", color="#EE7F55")
    ax.set_xticks(x); ax.set_xticklabels(ss, rotation=25, fontsize=8); ax.set_title(tt); ax.spines[["top", "right"]].set_visible(False)
axs[0].legend(fontsize=7, frameon=False, loc="lower left"); plt.tight_layout(); plt.savefig(f"{OUT}/figures/fig_category_split.png"); plt.close()
print(main.round(3).to_string()); print(cov); print(kim.round(3)); print(pd.concat([bsum, csum], axis=1).round(3)); print(json.dumps(judge, indent=1))
