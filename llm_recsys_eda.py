# %% [markdown]
# # Exploratory Data Analysis (EDA) of the Amazon Products 2023 catalogue
# Rebuilds exactly the same cleaned 20,000-product subset as the experiment (same code, same seed) and
# describes it. No API key is needed. Runtime: about 3-5 minutes. At the end `outputs_eda.zip` downloads.

# %%
import os, sys, subprocess
DRY_RUN = os.environ.get("DRY_RUN", "0") == "1"
if not DRY_RUN:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "datasets", "transformers", "matplotlib", "scikit-learn"], check=True)
import json, re, zipfile
from collections import Counter
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
SEED = 42; N_CATEGORIES = 10; N_PER_CATEGORY = 2000
EXCLUDE_CATEGORIES = {"Digital Music", "Books", "Kindle Store", "Movies and TV", "Magazine Subscriptions",
    "Gift Cards", "Software", "Video Games", "CDs and Vinyl", "Subscription Boxes", "Unknown", "Appstore for Android"}
OUT = "eda_outputs"; os.makedirs(OUT, exist_ok=True)
np.random.seed(SEED)

# %%
def clean_cat(fn):
    return str(fn).replace("meta_", "").replace("_and_", " and ").replace("_", " ").strip()

def as_list(x):
    if x is None: return []
    if isinstance(x, (list, tuple, np.ndarray)): return [str(i) for i in x if i is not None]
    return [str(x)]

def make_fake_catalogue(n=3000):
    """Offline test data only (DRY_RUN). Never used in the real experiment."""
    rs = np.random.default_rng(0)
    spec = {"meta_Clothing_Shoes_and_Jewelry": ["running shoes", "winter jacket", "leather wallet", "summer dress", "hiking boots"],
            "meta_Home_and_Kitchen": ["frying pan", "electric kettle", "knife set", "storage organiser", "coffee mug"],
            "meta_Electronics": ["bluetooth speaker", "wireless earbuds", "power bank", "noise cancelling headphones"],
            "meta_Automotive": ["seat covers", "led headlight bulbs", "car vacuum", "dashboard phone mount"],
            "meta_Cell_Phones_and_Accessories": ["iphone case", "car charger cable", "screen protector"],
            "meta_Digital_Music": ["album cd"]}
    adj = ["lightweight", "waterproof", "durable", "slim", "portable", "non-slip", "fast charging", "breathable", "warm"]
    rows = []
    for i in range(n):
        fn = list(spec)[i % len(spec)]; base = spec[fn][rs.integers(len(spec[fn]))]
        a = rs.choice(adj, 2, replace=False)
        rows.append({"parent_asin": f"A{i}", "filename": fn, "main_category": clean_cat(fn),
                     "title": f"Brand{i % 50} {a[0]} {base} with {a[1]} design model {i}",
                     "description": f"A {a[0]} {base} that is {a[1]} and great for everyday use, travel and gifts.",
                     "features": [f"{a[0]} build", f"{a[1]}", "easy to use"], "categories": [clean_cat(fn), base],
                     "price": float(rs.choice([np.nan, rs.uniform(5, 150)], p=[0.2, 0.8])), "rating_number": float(rs.integers(0, 5000)),
                     "average_rating": 4.2, "store": "x", "details": "", "date_first_available": None})
    rows.append(dict(rows[0]))  # duplicate to exercise de-duplication
    return pd.DataFrame(rows)

def load_catalogue():
    if DRY_RUN:
        return make_fake_catalogue()
    from datasets import load_dataset
    ds = load_dataset("milistu/AMAZON-Products-2023", split="train")
    ds = ds.remove_columns([c for c in ["embeddings", "image", "__index_level_0__"] if c in ds.column_names])
    return ds.to_pandas()

raw = load_catalogue()
print("raw rows:", len(raw)); print(raw.columns.tolist())
raw["top_category"] = raw["filename"].map(clean_cat)
stats = {"raw_rows": int(len(raw)), "raw_categories": raw["top_category"].value_counts().to_dict()}

df = raw.copy()
df["title"] = df["title"].fillna("").astype(str).str.strip()
df["description"] = df["description"].fillna("").astype(str)
df["features_l"] = df["features"].map(as_list)
df["categories_l"] = df["categories"].map(as_list)
df = df[~df["top_category"].isin(EXCLUDE_CATEGORIES)]
n0 = len(df)
df = df[df["title"].str.len() >= 10]                                   # missing / trivial titles
n1 = len(df)
df["norm_title"] = df["title"].str.lower().str.replace(r"[^a-z0-9 ]", " ", regex=True).str.split().str.join(" ")
df = df.drop_duplicates("parent_asin").drop_duplicates("norm_title")    # duplicate & near-duplicate listings
n2 = len(df)
df["text_len"] = (df["title"] + " " + df["description"] + " " + df["features_l"].map(" ".join)).str.split().str.len()
df = df[df["text_len"] >= 15]                                          # too little text to represent
n3 = len(df)
cats = df["top_category"].value_counts().head(N_CATEGORIES).index.tolist()
df = df[df["top_category"].isin(cats)]
cat_df = pd.concat([g.sample(min(len(g), N_PER_CATEGORY), random_state=SEED)
                    for _, g in df.groupby("top_category")]).reset_index(drop=True)
cat_df["price"] = pd.to_numeric(cat_df["price"], errors="coerce")
cat_df.loc[cat_df["price"] <= 0, "price"] = np.nan
cat_df["rating_number"] = pd.to_numeric(cat_df["rating_number"], errors="coerce").fillna(0)

def doc_text(r):
    feats = " ".join(r["features_l"][:6])
    path = " > ".join(r["categories_l"])
    return f"{r['title']}. Category: {r['top_category']} {path}. {feats} {r['description'][:600]}".strip()

cat_df["doc"] = cat_df.apply(doc_text, axis=1)
cat_df["iid"] = np.arange(len(cat_df))
stats.update({"after_scope_filter": n0, "after_title_filter": n1, "after_dedup": n2, "after_text_filter": n3,
              "subset_items": int(len(cat_df)), "subset_categories": cats,
              "subset_per_category": cat_df["top_category"].value_counts().to_dict(),
              "price_available_pct": round(100 * cat_df["price"].notna().mean(), 1),
              "median_price": float(cat_df["price"].median()),
              "mean_doc_words": round(float(cat_df["doc"].str.split().str.len().mean()), 1)})

# %% [markdown]
# ## EDA

# %%
E = {}
def miss(d):
    return {"title_missing_pct": round(100*(d["title"].fillna("").astype(str).str.strip()=="").mean(),2),
            "description_empty_pct": round(100*(d["description"].fillna("").astype(str).str.strip()=="").mean(),2),
            "features_empty_pct": round(100*(d["features"].map(as_list).map(len)==0).mean(),2),
            "price_missing_pct": round(100*pd.to_numeric(d["price"],errors="coerce").fillna(0).le(0).mean(),2),
            "rating_count_zero_pct": round(100*pd.to_numeric(d["rating_number"],errors="coerce").fillna(0).eq(0).mean(),2),
            "category_path_empty_pct": round(100*(d["categories"].map(as_list).map(len)==0).mean(),2)}
E["raw_missing"] = miss(raw); E["subset_missing"] = miss(cat_df)
E["raw_columns"] = raw.columns.tolist()
rp = pd.to_numeric(raw["price"], errors="coerce"); rp = rp[rp > 0]
E["raw_price"] = {k: float(v) for k, v in rp.describe(percentiles=[.05,.25,.5,.75,.95,.99]).items()}
p = cat_df["price"].dropna()
E["subset_price"] = {k: float(v) for k, v in p.describe(percentiles=[.05,.25,.5,.75,.95,.99]).items()}
cat_df["title_words"] = cat_df["title"].str.split().str.len()
cat_df["desc_words"] = cat_df["description"].str.split().str.len()
cat_df["n_features"] = cat_df["features_l"].map(len)
cat_df["path_depth"] = cat_df["categories_l"].map(len)
cat_df["doc_words"] = cat_df["doc"].str.split().str.len()
cat_df["avg_rating"] = pd.to_numeric(cat_df["average_rating"], errors="coerce")
try:
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    cat_df["doc_tokens"] = [len(x) for x in tk(cat_df["doc"].tolist(), add_special_tokens=True, truncation=False)["input_ids"]]
except Exception as e:
    print("tokenizer unavailable:", e); cat_df["doc_tokens"] = (cat_df["doc_words"]*1.3).round()
for c in ["title_words","desc_words","n_features","path_depth","doc_words","doc_tokens","rating_number","avg_rating"]:
    E[f"subset_{c}"] = {k: float(v) for k, v in cat_df[c].describe(percentiles=[.25,.5,.75,.95]).items()}
E["doc_over_128_tokens_pct"] = round(100*(cat_df["doc_tokens"]>128).mean(),1)
E["subset_unique_stores"] = int(cat_df["store"].nunique()) if "store" in cat_df else None
E["subset_unique_leaf_paths"] = int(cat_df["categories_l"].map(lambda l: " > ".join(l)).nunique())
g = cat_df.groupby("top_category")
tab = pd.DataFrame({"items": g.size(), "priced_pct": g["price"].apply(lambda s: round(100*s.notna().mean(),1)),
    "median_price": g["price"].median().round(2), "q1_price": g["price"].quantile(.25).round(2), "q3_price": g["price"].quantile(.75).round(2),
    "median_title_words": g["title_words"].median(), "median_doc_tokens": g["doc_tokens"].median(),
    "over_128_tokens_pct": g["doc_tokens"].apply(lambda s: round(100*(s>128).mean(),1)),
    "median_rating_count": g["rating_number"].median(), "mean_avg_rating": g["avg_rating"].mean().round(2),
    "desc_empty_pct": g["description"].apply(lambda s: round(100*(s.str.strip()=="").mean(),1)),
    "unique_leaf_paths": g["categories_l"].apply(lambda s: s.map(lambda l: " > ".join(l)).nunique())})
tab.to_csv(f"{OUT}/eda_category_table.csv")
from sklearn.feature_extraction.text import TfidfVectorizer
tv = TfidfVectorizer(stop_words="english", max_features=20000, min_df=5, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
X = tv.fit_transform(cat_df["title"]); vocab = np.array(tv.get_feature_names_out())
E["title_vocab_size_min_df5"] = int(len(vocab))
top = {}
for c, idx in cat_df.groupby("top_category").indices.items():
    m = np.asarray(X[idx].mean(axis=0)).ravel(); top[c] = vocab[m.argsort()[::-1][:8]].tolist()
E["top_title_terms"] = top
E["price_bins"] = pd.cut(p, [0,10,25,50,100,250,1e9], labels=["<10","10-25","25-50","50-100","100-250","250+"]).value_counts().sort_index().to_dict()
E["price_bins"] = {str(k): int(v) for k, v in E["price_bins"].items()}
with open(f"{OUT}/eda_stats.json","w") as f: json.dump(E, f, indent=1, default=str)

# figures
order = tab.sort_values("median_price").index.tolist()
fig, ax = plt.subplots(figsize=(10,5)); ax.boxplot([cat_df.loc[cat_df.top_category==c,"price"].dropna() for c in order], vert=False, showfliers=False)
ax.set_yticks(range(1,len(order)+1)); ax.set_yticklabels(order); ax.set_xscale("log"); ax.set_xlabel("Price (USD, log scale; outliers hidden)")
ax.set_title("Price distribution by category (priced items only)"); plt.tight_layout(); plt.savefig(f"{OUT}/fig_eda_price.png", dpi=150); plt.close()
fig, ax = plt.subplots(figsize=(10,4.5)); ax.hist(cat_df["doc_tokens"].clip(upper=600), bins=60, color="#2F6DB5")
ax.axvline(128, color="#E07A2F", ls="--"); ax.text(132, ax.get_ylim()[1]*0.9, "128-token encoder limit", color="#E07A2F")
ax.set_xlabel("Document length in MiniLM tokens (clipped at 600)"); ax.set_ylabel("Products"); ax.set_title("Length of the indexed product text")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_eda_doclen.png", dpi=150); plt.close()
rc = raw["top_category"].value_counts()
fig, ax = plt.subplots(figsize=(10,6)); cols = ["#E07A2F" if c in cats else ("#BBBBBB" if c in EXCLUDE_CATEGORIES else "#2F6DB5") for c in rc.index]
ax.barh(rc.index[::-1], rc.values[::-1], color=cols[::-1]); ax.set_xscale("log"); ax.set_xlabel("Products in the raw dataset (log scale)")
ax.set_title("Raw category distribution (orange = selected, grey = excluded as out of scope)"); plt.tight_layout(); plt.savefig(f"{OUT}/fig_eda_categories.png", dpi=150); plt.close()
fig, ax = plt.subplots(1,2,figsize=(11,4)); ax[0].hist(np.log10(cat_df["rating_number"]+1), bins=40, color="#2F6DB5")
ax[0].set_xlabel("log10(number of ratings + 1)"); ax[0].set_ylabel("Products"); ax[0].set_title("Popularity (number of ratings)")
ax[1].hist(cat_df["avg_rating"].dropna(), bins=40, color="#3B8C5A"); ax[1].set_xlabel("Average star rating"); ax[1].set_title("Average rating")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_eda_ratings.png", dpi=150); plt.close()
print(json.dumps({k: E[k] for k in ["subset_missing","subset_price","doc_over_128_tokens_pct"]}, indent=1)); print(tab)

# %%
with zipfile.ZipFile("outputs_eda.zip", "w") as z:
    for f in os.listdir(OUT): z.write(f"{OUT}/{f}", f)
    z.writestr("dataset_stats_check.json", json.dumps(stats, default=str))
if not DRY_RUN:
    from google.colab import files; files.download("outputs_eda.zip")
print("done")
