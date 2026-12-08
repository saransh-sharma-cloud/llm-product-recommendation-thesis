# %% [markdown]
# # LLM-Enhanced Product Recommendation — Full Experiment
# **Thesis:** An LLM-Enhanced Personalised Product Recommendation System for E-commerce Using Semantic Search and Intent Extraction
#
# Dataset: Amazon Products 2023 (`milistu/AMAZON-Products-2023`, Hugging Face).
#
# **How to run (Google Colab):**
# 1. Runtime → Change runtime type → **T4 GPU** (CPU also works, just slower).
# 2. Get a free Gemini API key at https://aistudio.google.com/apikey and add it in Colab's **Secrets** panel (key icon on the left) as `GEMINI_API_KEY`. Turn on "Notebook access".
# 3. Runtime → **Run all**. It takes about 45–75 minutes, mostly waiting on the LLM API rate limit.
# 4. At the end, `outputs.zip` downloads. Upload it back to Claude.
#
# If the run stops halfway (rate limit or disconnect), just **Run all** again. Every LLM call is cached on disk, so finished work is not repeated.
# If Colab disconnects and the runtime resets, the cache is lost. Option: mount Google Drive (set `USE_DRIVE = True` below) so the cache survives.

# %%
# ---------- Install (Colab) ----------
import os, sys
DRY_RUN = os.environ.get("DRY_RUN", "0") == "1"   # offline test mode: fake data + stub LLM
if not DRY_RUN:
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "rank_bm25", "faiss-cpu", "sentence-transformers",
                    "google-genai", "datasets", "scipy", "matplotlib", "scikit-learn"], check=True)

# %%
# ---------- Configuration ----------
import json, re, time, math, random, hashlib, zipfile, shutil
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

USE_DRIVE = True           # keep outputs + LLM cache on Google Drive (survives disconnects); set False to keep the LLM cache on Google Drive
SEED = 42
N_CATEGORIES = 10          # number of product categories in the stratified subset
N_PER_CATEGORY = 2000      # max items sampled per category  (≈20k items total)
N_SYNTHETIC_QUERIES = 150  # LLM-generated queries (50 simple, 50 use-case, 50 multi-constraint)
N_EXPLANATION_QUERIES = 30 # queries whose top-3 get explanations + quality rating
TOP_K = 10                 # list length evaluated
CANDIDATES = 100           # candidates retrieved before intent-aware re-ranking
W_CATEGORY = 0.30          # re-ranking weight: category agreement
W_BUDGET = 0.15            # re-ranking weight: budget compatibility
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Gemini models are chosen automatically (newest flash-lite for the pipeline, newest flash/pro for judging),
# with automatic fallback to the next model if one is retired, busy or out of free quota.
REQUESTS_PER_MINUTE = 4    # stay under the free-tier limit; raise it on a paid key
# Models are configurable: if a model name is retired, put any current Gemini model from AI Studio here.

EXCLUDE_CATEGORIES = {  # media / non-physical products — out of scope for product recommendation
    "Digital Music", "Books", "Kindle Store", "Movies and TV", "Magazine Subscriptions",
    "Gift Cards", "Software", "Video Games", "CDs and Vinyl", "Subscription Boxes", "Unknown", "Appstore for Android"}

OUT = "outputs"
if USE_DRIVE and not DRY_RUN:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = "/content/drive/MyDrive/llm_recsys_outputs"
os.makedirs(f"{OUT}/figures", exist_ok=True)
random.seed(SEED); np.random.seed(SEED)

def save_json(obj, name):
    with open(f"{OUT}/{name}", "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

save_json({k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, bool))}, "config.json")

# %% [markdown]
# ## 1. LLM client (Gemini) with disk cache, rate limiting and retries

# %%
class LLM:
    """Gemini wrapper with disk cache, rate limiting, retries and automatic model fallback.
    `models` is an ordered list; if a model is retired (404), busy (503) or out of quota (429),
    the next one is used. Answers are cached per (model, prompt) and re-used from any model in the list."""
    def __init__(self, models, cache_path, role):
        self.models = [m for m in (models if isinstance(models, list) else [models]) if m]
        self.cache_path, self.role = cache_path, role
        self.cache, self.used, self.dead = {}, Counter(), set()
        for fn in os.listdir(OUT):                      # re-use every earlier cache file (also older runs)
            if fn.startswith("llm_cache") and fn.endswith(".jsonl"):
                with open(f"{OUT}/{fn}") as f:
                    for line in f:
                        try:
                            r = json.loads(line); self.cache[r["k"]] = r["v"]
                        except Exception:
                            pass
        self.last = 0.0
        self.calls = 0
        if not DRY_RUN:
            from google import genai
            from google.genai import types
            key = os.environ.get("GEMINI_API_KEY")
            if not key:
                try:
                    from google.colab import userdata
                    key = userdata.get("GEMINI_API_KEY")
                except Exception:
                    import getpass
                    key = getpass.getpass("Gemini API key: ")
            self.client = genai.Client(api_key=key)
            self.types = types

    @staticmethod
    def parse(text):
        t = (text or "").strip()
        t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
        try:
            return json.loads(t)
        except Exception:
            m = re.search(r"(\{.*\}|\[.*\])", t, re.S)
            try:
                return json.loads(m.group(1)) if m else None
            except Exception:
                return None

    @staticmethod
    def key(model, prompt):
        return hashlib.sha256((model + "||" + prompt).encode()).hexdigest()

    def json(self, prompt, tag="", stub=None):
        for m in self.models:                           # cached answer from any model in the list
            k = self.key(m, prompt)
            if k in self.cache:
                self.used[m] += 1
                return self.cache[k], 0.0
        if DRY_RUN:
            out, dt, m = stub(prompt), 0.01, self.models[0]
        else:
            out, dt, m = None, 0.0, None
            fails = Counter()
            for attempt in range(60):
                alive = [x for x in self.models if x not in self.dead]
                if not alive:
                    break
                m = alive[0]
                wait = 60.0 / REQUESTS_PER_MINUTE - (time.time() - self.last)
                if wait > 0:
                    time.sleep(wait)
                try:
                    t0 = time.time(); self.last = t0
                    resp = self.client.models.generate_content(
                        model=m, contents=prompt,
                        config=self.types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json"))
                    dt = time.time() - t0
                    out = self.parse(resp.text)
                    if out is not None:
                        break
                    fails[m] += 1
                except Exception as e:
                    msg = str(e)
                    fails[m] += 1
                    code = ("404" if ("404" in msg or "NOT_FOUND" in msg) else
                            "429" if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) else
                            "503" if ("503" in msg or "UNAVAILABLE" in msg) else "other")
                    print(f"  [{self.role}:{m}] {code} ({msg[:90]})")
                    daily = "per day" in msg.lower() or "PerDay" in msg
                    if code == "404" or (code == "429" and (daily or fails[m] >= 3)) or fails[m] >= 6:
                        self.dead.add(m)
                        nxt = [x for x in self.models if x not in self.dead]
                        print(f"  → {self.role}: switching from {m} to {nxt[0] if nxt else 'NONE'}")
                        continue
                    time.sleep(min(60, 8 * 2 ** min(fails[m], 3)))
            if out is None:
                raise RuntimeError(
                    f"All {self.role} models failed (quota/availability): {self.models}. Progress is saved. "
                    "Either enable billing on the API key (aistudio.google.com) or re-run this cell later.")
        self.calls += 1
        self.used[m] += 1
        k = self.key(m, prompt)
        self.cache[k] = out
        with open(self.cache_path, "a") as f:
            f.write(json.dumps({"k": k, "v": out, "model": m}) + "\n")
        return out, dt

# %%
# ---------- Ordered Gemini model lists (automatic fallback if one is retired / busy / out of quota) ----------
def model_lists():
    from google import genai
    try:
        from google.colab import userdata
        key = userdata.get("GEMINI_API_KEY")
    except Exception:
        key = os.environ.get("GEMINI_API_KEY")
    c = genai.Client(api_key=key)
    names = [m.name.replace("models/", "") for m in c.models.list()
             if "generateContent" in (m.supported_actions or [])]
    bad = ["image", "tts", "audio", "live", "embedding", "vision", "thinking", "exp", "learnlm", "gemma", "robotics", "computer", "latest", "preview"]
    names = [n for n in names if n.startswith("gemini") and not any(b in n for b in bad)]
    def ver(n):
        m = re.search(r"gemini-(\d+(?:\.\d+)?)", n); return float(m.group(1)) if m else 0
    lite = sorted([n for n in names if "lite" in n], key=ver, reverse=True)
    flash = sorted([n for n in names if "flash" in n and "lite" not in n], key=ver, reverse=True)
    pro = sorted([n for n in names if "pro" in n], key=ver, reverse=True)
    worker = lite + flash
    judge = flash + pro + [n for n in lite if n != (worker[0] if worker else None)]
    return worker, judge

if DRY_RUN:
    WORKER_MODELS, JUDGE_MODELS = ["stub-worker"], ["stub-judge"]
else:
    WORKER_MODELS, JUDGE_MODELS = model_lists()
print("Pipeline LLM order:", WORKER_MODELS)
print("Judge LLM order   :", JUDGE_MODELS)

# %% [markdown]
# ## 2. Load dataset and build a stratified, cleaned subset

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
save_json(stats, "dataset_stats.json")
print(json.dumps(stats, indent=1, default=str)[:1500])

# %% [markdown]
# ## 3. Indexes: BM25 (sparse) and Sentence-BERT + FAISS HNSW (dense)

# %%
import faiss
from rank_bm25 import BM25Okapi
STOP = set("a an the and or of for to in on with without by from at is are be this that it its as under over less than more i im need want looking some any my me".split())
def tok(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]

t0 = time.time()
bm25 = BM25Okapi([tok(d) for d in cat_df["doc"]])
bm25_build = time.time() - t0

if DRY_RUN:
    class Embedder:
        def encode(self, texts, **kw):
            M = np.zeros((len(texts), 384), dtype="float32")
            for i, t in enumerate(texts):
                ws = tok(t)
                for w in ws + [a + "_" + b for a, b in zip(ws, ws[1:])]:
                    h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                    M[i, h % 384] += 1 if (h >> 9) % 2 else -1
            M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
            return M
    embedder = Embedder()
else:
    import torch
    from sentence_transformers import SentenceTransformer
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = SentenceTransformer(EMBED_MODEL, device=DEVICE)
    embedder.max_seq_length = 128          # product text is truncated to 128 word-pieces (fast; title+category+features come first)
    if DEVICE == "cpu":
        torch.set_num_threads(os.cpu_count() or 2)
    print("Embedding device:", DEVICE, "| max_seq_length:", embedder.max_seq_length)

def embed(texts, progress=False):
    return np.asarray(embedder.encode(list(texts), batch_size=64, normalize_embeddings=True,
                                      show_progress_bar=progress), dtype="float32")

t0 = time.time()
emb_cache = f"{OUT}/catalogue_embeddings.npy"
if os.path.exists(emb_cache) and not DRY_RUN and np.load(emb_cache).shape[0] == len(cat_df):
    E = np.load(emb_cache); print("loaded catalogue embeddings from Drive")
else:
    E = embed(cat_df["doc"].tolist(), progress=not DRY_RUN)
    if not DRY_RUN: np.save(emb_cache, E)
embed_time = time.time() - t0
index = faiss.IndexHNSWFlat(E.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
index.hnsw.efConstruction = 100
index.add(E)
index.hnsw.efSearch = 256
save_json({"bm25_build_s": bm25_build, "embed_catalogue_s": embed_time, "embedding_dim": int(E.shape[1]),
           "items": int(E.shape[0])}, "index_stats.json")
print(f"embedded {E.shape} in {embed_time:.1f}s")

# %% [markdown]
# ## 4. Query set: LLM-generated synthetic queries + manually authored queries

# %%
llm = LLM(WORKER_MODELS, f"{OUT}/llm_cache_worker.jsonl", "pipeline")
judge = LLM(JUDGE_MODELS, f"{OUT}/llm_cache_judge.jsonl", "judge")

COMPLEXITY_HELP = {
    "simple": "a short query (3–7 words) naming only the kind of product",
    "use_case": "a query (8–16 words) naming the kind of product AND what the shopper will use it for, plus at most one preference",
    "multi_constraint": "a query (10–22 words) with the kind of product, the intended use, one or two preferences, and the budget 'under $BUDGET'",
}

def budget_for(price):
    return int(math.ceil(price * 1.25 / 5.0) * 5)

eligible = cat_df[cat_df["description"].str.len() + cat_df["features_l"].map(len) > 0]
per_cat = max(1, N_SYNTHETIC_QUERIES // len(cats))
seed_items = []
for c in cats:
    pool = eligible[(eligible["top_category"] == c) & eligible["price"].notna()]
    seed_items += pool.sample(min(per_cat, len(pool)), random_state=SEED).index.tolist()
seed_items = seed_items[:N_SYNTHETIC_QUERIES]
cx_cycle = ["simple", "use_case", "multi_constraint"]

def product_card(r, desc_chars=250):
    feats = "; ".join(r["features_l"][:4])[:300]
    price = f"${r['price']:.2f}" if pd.notna(r["price"]) else "unknown"
    return f"Title: {r['title'][:200]}\nCategory: {r['top_category']} > {' > '.join(r['categories_l'][-3:])}\nPrice: {price}\nFeatures: {feats}\nDescription: {r['description'][:desc_chars]}"

def stub_querygen(prompt):
    ids = re.findall(r"### ITEM (\d+)", prompt)
    out = []
    for i in ids:
        title = re.search(rf"### ITEM {i}.*?Title: (.*?)\n", prompt, re.S).group(1)
        out.append({"id": int(i), "query": " ".join(title.split()[:4]).lower() + " for everyday use"})
    return out

synthetic = []
BATCH = 5
for b in range(0, len(seed_items), BATCH):
    chunk = seed_items[b:b + BATCH]
    blocks = []
    for j, idx in enumerate(chunk):
        r = cat_df.loc[idx]
        cx = cx_cycle[(b + j) % 3]
        instr = COMPLEXITY_HELP[cx].replace("BUDGET", str(budget_for(r["price"])))
        blocks.append(f"### ITEM {b + j}\nWrite {instr}.\n{product_card(r)}")
    prompt = ("You create realistic e-commerce search queries for evaluating a recommender system.\n"
              "For each ITEM, write ONE natural-language query that a shopper who would be happy with this product might type.\n"
              "Rules: describe the NEED, not the listing — do not copy the title, do not use brand names, model numbers or exact title phrases; "
              "write like a real shopper; follow the requested length and content for each item.\n\n"
              + "\n\n".join(blocks) +
              '\n\nReturn JSON: [{"id": <item number>, "query": "<query>"}, ...]')
    out, _ = llm.json(prompt, stub=stub_querygen)
    by_id = {int(o["id"]): o["query"] for o in out if isinstance(o, dict) and "id" in o}
    for j, idx in enumerate(chunk):
        q = by_id.get(b + j)
        if q:
            r = cat_df.loc[idx]
            cx = cx_cycle[(b + j) % 3]
            synthetic.append({"qid": f"S{b + j:03d}", "query": q.strip(), "source": "synthetic", "complexity": cx,
                              "source_iid": int(r["iid"]), "source_category": r["top_category"],
                              "given_budget": budget_for(r["price"]) if cx == "multi_constraint" else None})
print(len(synthetic), "synthetic queries")

# Manually authored queries — written by the researcher to cover a range of intent complexity.
MANUAL = [
    ("waterproof hiking boots", "simple"),
    ("phone case", "simple"),
    ("non-stick frying pan", "simple"),
    ("car seat covers", "simple"),
    ("bluetooth speaker", "simple"),
    ("women's running shoes", "simple"),
    ("cordless drill", "simple"),
    ("dog bed", "simple"),
    ("comfortable sneakers I can wear all day at work standing on my feet", "use_case"),
    ("a stand to hold my phone on the car dashboard while using GPS", "use_case"),
    ("something to keep coffee hot during my long commute", "use_case"),
    ("a kitchen gadget to chop vegetables quickly for meal prep", "use_case"),
    ("charger cable for charging my phone in the car on road trips", "use_case"),
    ("a warm jacket for walking the dog on cold winter mornings", "use_case"),
    ("storage organiser to tidy up a small bathroom", "use_case"),
    ("headphones for blocking noise while studying in a library", "use_case"),
    ("a gift for a teenage boy who likes gaming and tech", "use_case"),
    ("tool to clean the inside of my car seats and floor mats", "use_case"),
    ("lightweight waterproof jacket for hiking in rain, packable, under $80", "multi_constraint"),
    ("durable protective case for an iPhone with a strong grip, under $20", "multi_constraint"),
    ("cast iron skillet for searing steak, pre-seasoned, under $40", "multi_constraint"),
    ("men's leather wallet, slim, with RFID blocking, under $30", "multi_constraint"),
    ("wireless earbuds for running that stay in place, sweat resistant, under $50", "multi_constraint"),
    ("set of LED headlight bulbs for my car, bright white, easy install, under $40", "multi_constraint"),
    ("women's summer dress, breathable cotton, casual, for a beach holiday under $35", "multi_constraint"),
    ("electric kettle with temperature control for green tea, under $60", "multi_constraint"),
    ("portable power bank for travel, fast charging, fits in a pocket, under $30", "multi_constraint"),
    ("kids' backpack for school, lightweight with bottle pockets, under $25", "multi_constraint"),
    ("non-slip yoga mat, thick for knee support, easy to carry, under $30", "multi_constraint"),
    ("set of kitchen knives with a block, stays sharp, for a beginner cook under $70", "multi_constraint"),
]
manual = [{"qid": f"M{i:03d}", "query": q, "source": "manual", "complexity": cx, "source_iid": None,
           "source_category": None, "given_budget": (int(re.search(r"\$(\d+)", q).group(1)) if "$" in q else None)}
          for i, (q, cx) in enumerate(MANUAL)]
queries = pd.DataFrame(synthetic + manual)
queries["source_iid"] = pd.Series([int(x) if pd.notna(x) else None for x in queries["source_iid"]], dtype=object, index=queries.index)
queries.to_csv(f"{OUT}/queries.csv", index=False)
queries["complexity"].value_counts()

# %% [markdown]
# ## 5. LLM intent extraction

# %%
INTENT_SCHEMA = ('{"product_type": str, "category": one of the CATEGORY LIST or null, "intended_use": str or null, '
                 '"preferences": [str], "constraints": [str], "budget_min": number or null, "budget_max": number or null}')

def intent_prompt(q):
    return ("Extract the shopper's intent from an e-commerce query as JSON.\n"
            f"CATEGORY LIST: {json.dumps(cats)}\n"
            f"Schema: {INTENT_SCHEMA}\n"
            "product_type: the kind of product in a few words. preferences: desired qualities (e.g. 'lightweight', 'waterproof'). "
            "constraints: hard requirements other than price (size, compatibility, gender, age). budget_*: numbers in USD only if stated. "
            "Use null / [] when not stated; do not invent.\n"
            f"Query: {q}")

def stub_intent(prompt):
    q = prompt.split("Query: ")[-1]
    b = re.search(r"\$(\d+)", q)
    cat = next((c for c in cats if any(w in q.lower() for w in tok(c))), None)
    return {"product_type": " ".join(q.split()[:3]), "category": cat, "intended_use": None,
            "preferences": [], "constraints": [], "budget_min": None, "budget_max": float(b.group(1)) if b else None}

intents, intent_lat = {}, []
for i, r in queries.iterrows():
    out, dt = llm.json(intent_prompt(r["query"]), stub=stub_intent)
    if not isinstance(out, dict): out = {}
    intents[r["qid"]] = out
    if dt: intent_lat.append(dt)
    if i % 25 == 0: print(f"intent {i}/{len(queries)}")
with open(f"{OUT}/intents.jsonl", "w") as f:
    for q, it in intents.items():
        f.write(json.dumps({"qid": q, **it}) + "\n")

def num(x):
    try:
        return float(x) if x is not None and str(x).strip() != "" else None
    except Exception:
        return None

# intent-extraction quality (where ground truth is known)
syn = queries[queries.source == "synthetic"]
cat_acc = np.mean([intents[q].get("category") == c for q, c in zip(syn.qid, syn.source_category)])
bq = queries[queries.given_budget.notna()]
budget_acc = np.mean([num(intents[q].get("budget_max")) is not None and abs(num(intents[q].get("budget_max")) - b) < 0.51
                      for q, b in zip(bq.qid, bq.given_budget)])
no_budget = queries[queries.given_budget.isna()]
budget_halluc = np.mean([num(intents[q].get("budget_max")) is not None for q in no_budget.qid])
fill = {f: float(np.mean([bool(intents[q].get(f)) for q in queries.qid])) for f in
        ["product_type", "category", "intended_use", "preferences", "constraints"]}
intent_eval = {"category_accuracy_synthetic": float(cat_acc), "budget_extraction_accuracy": float(budget_acc),
               "n_budget_queries": int(len(bq)), "budget_hallucination_rate": float(budget_halluc),
               "field_fill_rate": fill,
               "mean_latency_s": float(np.mean(intent_lat)) if intent_lat else None,
               "median_latency_s": float(np.median(intent_lat)) if intent_lat else None}
save_json(intent_eval, "intent_eval.json"); intent_eval

# %% [markdown]
# ## 6. Retrieval systems
# | System | Description |
# |---|---|
# | Popularity | most-reviewed items overall (lower bound) |
# | BM25 | keyword retrieval on raw query |
# | Dense | Sentence-BERT + FAISS on raw query (embedding-only baseline) |
# | Dense+Intent | query embedding fused with LLM-intent text (no re-ranking) |
# | Full | Dense+Intent retrieval + intent-aware re-ranking (category + budget) |
# | Full−Budget, Full−Category | ablations of the re-ranker |

# %%
pop_top = cat_df.sort_values("rating_number", ascending=False)["iid"].head(TOP_K).tolist()
prices = cat_df["price"].values
item_cat = cat_df["top_category"].values

def intent_text(it):
    parts = [it.get("product_type") or ""]
    if it.get("intended_use"): parts.append("for " + str(it["intended_use"]))
    parts += [str(p) for p in (it.get("preferences") or [])] + [str(c) for c in (it.get("constraints") or [])]
    if it.get("category"): parts.append(str(it["category"]))
    return ". ".join(p for p in parts if p)

def budget_score(iid, it):
    bmax, bmin, p = num(it.get("budget_max")), num(it.get("budget_min")), prices[iid]
    if bmax is None and bmin is None: return 0.0
    if np.isnan(p): return 0.0
    s = 1.0
    if bmax is not None and p > bmax: s = -min(1.0, (p - bmax) / bmax)
    if bmin is not None and p < bmin: s = min(s, -min(1.0, (bmin - p) / bmin))
    return s

def rerank(cands, sims, it, w_cat, w_bud):
    c = it.get("category")
    scored = [(s + (w_cat * (1.0 if c and item_cat[i] == c else 0.0)) + w_bud * budget_score(i, it), i)
              for i, s in zip(cands, sims)]
    return [i for _, i in sorted(scored, key=lambda x: -x[0])]

runs, lat = {}, defaultdict(list)
for _, r in queries.iterrows():
    q, it = r["query"], intents[r["qid"]]
    out = {"Popularity": pop_top}
    t0 = time.time(); sc = bm25.get_scores(tok(q)); out["BM25"] = np.argsort(-sc)[:TOP_K].tolist(); lat["BM25"].append(time.time() - t0)
    t0 = time.time(); qv = embed([q]); D, I = index.search(qv, TOP_K); out["Dense"] = I[0].tolist(); lat["Dense"].append(time.time() - t0)
    t0 = time.time()
    it_txt = intent_text(it)
    fused = qv + embed([it_txt]) if it_txt else qv
    fused /= np.linalg.norm(fused)
    D, I = index.search(fused.astype("float32"), CANDIDATES)
    cands, sims = I[0].tolist(), D[0].tolist()
    lat["Dense+Intent retrieval"].append(time.time() - t0)
    out["Dense+Intent"] = cands[:TOP_K]
    t0 = time.time(); out["Full"] = rerank(cands, sims, it, W_CATEGORY, W_BUDGET)[:TOP_K]; lat["Re-rank"].append(time.time() - t0)
    out["Full−Budget"] = rerank(cands, sims, it, W_CATEGORY, 0.0)[:TOP_K]
    out["Full−Category"] = rerank(cands, sims, it, 0.0, W_BUDGET)[:TOP_K]
    runs[r["qid"]] = {k: [int(x) for x in v] for k, v in out.items()}
SYSTEMS = ["Popularity", "BM25", "Dense", "Dense+Intent", "Full", "Full−Budget", "Full−Category"]
with open(f"{OUT}/runs.json", "w") as f: json.dump(runs, f)
latency = {k: {"mean_ms": 1000 * float(np.mean(v)), "p95_ms": 1000 * float(np.percentile(v, 95))} for k, v in lat.items()}
latency["LLM intent extraction"] = {"mean_ms": 1000 * (intent_eval["mean_latency_s"] or 0), "p95_ms": 1000 * float(np.percentile(intent_lat, 95)) if intent_lat else 0}
save_json(latency, "latency.json"); latency

# %% [markdown]
# ## 7. LLM-as-judge relevance labelling (pooled, graded 0/1/2)

# %%
def judge_prompt(q, pool_ids):
    lines = []
    for n, iid in enumerate(pool_ids):
        r = cat_df.iloc[iid]
        price = f"${r['price']:.2f}" if pd.notna(r["price"]) else "unknown"
        lines.append(f"P{n}: {r['title'][:160]} | {r['top_category']} > {' > '.join(r['categories_l'][-2:])} | price {price} | "
                     f"{'; '.join(r['features_l'][:2])[:160]}")
    return ("You are an expert relevance assessor for an e-commerce recommender evaluation.\n"
            f"Shopper query: \"{q}\"\n\n"
            "Grade EACH product:\n"
            "2 = fully relevant: the right kind of product AND it satisfies the stated use, preferences and budget.\n"
            "1 = partially relevant: the right kind of product (or a close substitute) but misses or cannot be confirmed on "
            "a stated requirement (e.g. over budget, wrong size/gender, price unknown when a budget is stated).\n"
            "0 = not relevant.\n"
            "Judge only from the information shown. Be strict and consistent.\n\nProducts:\n" + "\n".join(lines) +
            '\n\nReturn JSON mapping every product id to its grade, e.g. {"P0": 2, "P1": 0, ...}')

def stub_judge(prompt):
    q = re.search(r'Shopper query: "(.*?)"', prompt).group(1)
    qt = set(tok(q)); out = {}
    for m in re.finditer(r"^(P\d+): (.*)$", prompt, re.M):
        ov = len(qt & set(tok(m.group(2))))
        out[m.group(1)] = 2 if ov >= 3 else (1 if ov >= 1 else 0)
    return out

qrels, judge_calls = {}, 0
rng = random.Random(SEED)
for n, (_, r) in enumerate(queries.iterrows()):
    pool = sorted({i for s in SYSTEMS for i in runs[r["qid"]][s]} | ({r["source_iid"]} if pd.notna(r["source_iid"]) else set()))
    rng.shuffle(pool)                       # random order → no position bias toward any system
    out, _ = judge.json(judge_prompt(r["query"], pool), stub=stub_judge)
    g = {}
    for k, iid in enumerate(pool):
        v = out.get(f"P{k}", 0) if isinstance(out, dict) else 0
        try: v = int(v)
        except Exception: v = 0
        g[int(iid)] = max(0, min(2, v))
    qrels[r["qid"]] = g
    if n % 25 == 0: print(f"judged {n}/{len(queries)}")
with open(f"{OUT}/qrels.json", "w") as f: json.dump(qrels, f)
pool_sizes = [len(v) for v in qrels.values()]
src_grades = [qrels[q][int(i)] for q, i in zip(syn.qid, syn.source_iid)]
judge_sanity = {"mean_pool_size": float(np.mean(pool_sizes)),
                "total_judgements": int(sum(pool_sizes)),
                "grade_distribution": {str(k): int(v) for k, v in Counter(x for v in qrels.values() for x in v.values()).items()},
                "source_item_grade_distribution": {str(k): int(v) for k, v in Counter(src_grades).items()},
                "source_item_judged_relevant_pct(grade>=1)": float(100 * np.mean([x >= 1 for x in src_grades])),
                "source_item_judged_fully_relevant_pct(grade=2)": float(100 * np.mean([x == 2 for x in src_grades]))}
save_json(judge_sanity, "judge_sanity.json"); judge_sanity

# %%
# Sample for MANUAL verification of the LLM judge. Open judge_review_sample.csv, fill the column human_grade (0/1/2)
# for each row WITHOUT looking at llm_grade first, save it as judge_review_sample_filled.csv in the outputs folder,
# then run the next cell to get the agreement (Cohen's kappa). ~60 rows, 20–30 minutes.
rows = []
for q, g in qrels.items():
    qtext = queries.set_index("qid").loc[q, "query"]
    for iid, grade in g.items():
        r = cat_df.iloc[iid]
        rows.append({"qid": q, "query": qtext, "iid": iid, "title": r["title"][:200], "category": r["top_category"],
                     "price": r["price"], "features": "; ".join(r["features_l"][:3])[:300], "llm_grade": grade})
allj = pd.DataFrame(rows)
sample = pd.concat([d.sample(min(len(d), 20), random_state=SEED)
                    for _, d in allj.groupby("llm_grade")]).sample(frac=1, random_state=SEED)
sample.assign(human_grade="").drop(columns=["llm_grade"]).to_csv(f"{OUT}/judge_review_sample.csv", index=False)
sample[["qid", "iid", "llm_grade"]].to_csv(f"{OUT}/judge_review_key.csv", index=False)
print("wrote judge_review_sample.csv with", len(sample), "rows")

# %%
filled = f"{OUT}/judge_review_sample_filled.csv"
if os.path.exists(filled):
    from sklearn.metrics import cohen_kappa_score
    h = pd.read_csv(filled).merge(pd.read_csv(f"{OUT}/judge_review_key.csv"), on=["qid", "iid"])
    h = h[h["human_grade"].notna()]
    agree = {"n": int(len(h)), "exact_agreement": float((h.human_grade.astype(int) == h.llm_grade).mean()),
             "cohen_kappa_3level": float(cohen_kappa_score(h.human_grade.astype(int), h.llm_grade)),
             "cohen_kappa_weighted": float(cohen_kappa_score(h.human_grade.astype(int), h.llm_grade, weights="linear")),
             "binary_agreement_strict(=2)": float(((h.human_grade.astype(int) == 2) == (h.llm_grade == 2)).mean())}
    save_json(agree, "judge_human_agreement.json"); print(agree)
else:
    print("No filled review file yet — skip (optional step).")

# %% [markdown]
# ## 8. Metrics: Precision@k, Recall@k, NDCG@k, MRR (strict: grade 2; lenient: grade ≥ 1)

# %%
def metrics_for(ranked, g, thr, k):
    rel = [1 if g.get(i, 0) >= thr else 0 for i in ranked[:k]]
    total = sum(1 for v in g.values() if v >= thr)
    gains = [(2 ** g.get(i, 0) - 1) for i in ranked[:k]]
    dcg = sum(x / math.log2(n + 2) for n, x in enumerate(gains))
    ideal = sorted([(2 ** v - 1) for v in g.values()], reverse=True)[:k]
    idcg = sum(x / math.log2(n + 2) for n, x in enumerate(ideal))
    first = next((n + 1 for n, x in enumerate(rel) if x), None)
    return {"P": sum(rel) / k, "R": sum(rel) / total if total else np.nan,
            "NDCG": dcg / idcg if idcg else np.nan, "RR": 1 / first if first else 0.0}

recs = []
for _, r in queries.iterrows():
    g = qrels[r["qid"]]
    for level, thr in [("strict", 2), ("lenient", 1)]:
        if not any(v >= thr for v in g.values()):
            continue                      # query has no relevant item at this level → excluded (reported)
        for s in SYSTEMS:
            row = {"qid": r["qid"], "source": r["source"], "complexity": r["complexity"],
                   "category": r["source_category"], "level": level, "system": s}
            for k in (5, 10):
                m = metrics_for(runs[r["qid"]][s], g, thr, k)
                row[f"P@{k}"], row[f"R@{k}"], row[f"NDCG@{k}"] = m["P"], m["R"], m["NDCG"]
            row["MRR"] = metrics_for(runs[r["qid"]][s], g, thr, 10)["RR"]
            recs.append(row)
pq = pd.DataFrame(recs)
pq.to_csv(f"{OUT}/per_query_metrics.csv", index=False)
MCOLS = ["P@5", "P@10", "R@5", "R@10", "NDCG@5", "NDCG@10", "MRR"]
main = pq.groupby(["level", "system"])[MCOLS].mean().reindex(SYSTEMS, level=1)
main["n_queries"] = pq.groupby(["level", "system"]).size().reindex(main.index)
main.round(4).to_csv(f"{OUT}/metrics_main.csv")
excluded = {lvl: int(len(queries) - pq[(pq.level == lvl) & (pq.system == "Full")].shape[0]) for lvl in ["strict", "lenient"]}
save_json({"queries_total": int(len(queries)), "queries_excluded_no_relevant": excluded}, "query_coverage.json")
main.round(3)

# %% [markdown]
# ## 9. Significance tests and confidence intervals

# %%
from scipy.stats import wilcoxon
def boot_ci(x, n=2000):
    x = np.asarray(x); rs = np.random.default_rng(SEED)
    b = [rs.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

sig, cis = [], []
for lvl in ["strict", "lenient"]:
    d = pq[pq.level == lvl]
    piv = {m: d.pivot(index="qid", columns="system", values=m) for m in ["NDCG@10", "MRR", "P@10"]}
    for s in SYSTEMS:
        lo, hi = boot_ci(piv["NDCG@10"][s].dropna())
        cis.append({"level": lvl, "system": s, "NDCG@10_mean": float(piv["NDCG@10"][s].mean()), "ci_low": lo, "ci_high": hi})
    for a, b in [("Full", "Dense"), ("Full", "BM25"), ("Full", "Dense+Intent"), ("Dense+Intent", "Dense"),
                 ("Full", "Full−Budget"), ("Full", "Full−Category"), ("Dense", "BM25")]:
        for m in ["NDCG@10", "MRR", "P@10"]:
            x, y = piv[m][a], piv[m][b]
            ok = x.notna() & y.notna()
            diff = (x[ok] - y[ok])
            try:
                p = wilcoxon(x[ok], y[ok], zero_method="zsplit").pvalue if (diff != 0).any() else 1.0
            except Exception:
                p = np.nan
            sig.append({"level": lvl, "A": a, "B": b, "metric": m, "mean_A": float(x[ok].mean()), "mean_B": float(y[ok].mean()),
                        "diff": float(diff.mean()), "rel_change_pct": float(100 * diff.mean() / y[ok].mean()) if y[ok].mean() else np.nan,
                        "wins": int((diff > 0).sum()), "ties": int((diff == 0).sum()), "losses": int((diff < 0).sum()),
                        "p_value": float(p), "n": int(ok.sum())})
pd.DataFrame(sig).to_csv(f"{OUT}/significance.csv", index=False)
pd.DataFrame(cis).to_csv(f"{OUT}/ndcg10_ci.csv", index=False)
pd.DataFrame(sig)[lambda d: (d.level == "strict") & (d.metric == "NDCG@10")].round(4)

# %% [markdown]
# ## 10. Breakdowns (query source, complexity, category)

# %%
for col in ["source", "complexity", "category"]:
    t = pq.groupby(["level", col, "system"])[["NDCG@10", "MRR", "P@10", "R@10"]].mean()
    t["n"] = pq.groupby(["level", col, "system"]).size()
    t.round(4).to_csv(f"{OUT}/breakdown_by_{col}.csv")
pq[pq.level == "strict"].pivot_table(index="complexity", columns="system", values="NDCG@10").reindex(columns=SYSTEMS).round(3)

# %% [markdown]
# ## 11. LLM-generated explanations + quality assessment

# %%
def stub_expl(prompt):
    return {f"P{i}": "This product matches the type of item you asked for." for i in range(3)}
def stub_rate(prompt):
    return {f"P{i}": {"relevance": 4, "clarity": 5, "usefulness": 4, "faithful": True} for i in range(3)}

exp_q = pd.concat([queries[queries.source == "manual"].sample(10, random_state=SEED),
                   queries[queries.source == "synthetic"].sample(N_EXPLANATION_QUERIES - 10, random_state=SEED)])
exp_rows = []
for _, r in exp_q.iterrows():
    top = runs[r["qid"]]["Full"][:3]
    it = intents[r["qid"]]
    cards = "\n\n".join(f"P{n}:\n{product_card(cat_df.iloc[i], 300)}" for n, i in enumerate(top))
    p = ("You are a shopping assistant. For each recommended product, write ONE or TWO short sentences telling the shopper "
         "why it fits their request. Refer to the specific needs in the query (use, preferences, budget). "
         "Use ONLY facts shown in the product information — never invent features, materials or prices. "
         "If a requirement cannot be confirmed from the information, say so briefly.\n\n"
         f"Shopper query: \"{r['query']}\"\nExtracted intent: {json.dumps(it)}\n\nProducts:\n{cards}\n\n"
         'Return JSON: {"P0": "...", "P1": "...", "P2": "..."}')
    ex, dt = llm.json(p, stub=stub_expl)
    rp = ("Rate explanations written by a shopping assistant. For each product give integer scores 1–5 for "
          "relevance (does it address the shopper's stated needs), clarity (easy to understand), usefulness (helps decide), "
          "and faithful = true/false (false if it states ANY fact not supported by the product information).\n\n"
          f"Shopper query: \"{r['query']}\"\n\n" +
          "\n\n".join(f"P{n} product information:\n{product_card(cat_df.iloc[i], 300)}\nP{n} explanation: {ex.get(f'P{n}', '') if isinstance(ex, dict) else ''}"
                      for n, i in enumerate(top)) +
          '\n\nReturn JSON: {"P0": {"relevance": int, "clarity": int, "usefulness": int, "faithful": bool}, ...}')
    rt, _ = judge.json(rp, stub=stub_rate)
    for n, i in enumerate(top):
        s = (rt or {}).get(f"P{n}", {}) if isinstance(rt, dict) else {}
        exp_rows.append({"qid": r["qid"], "query": r["query"], "rank": n + 1, "iid": int(i),
                         "title": cat_df.iloc[i]["title"][:150], "judged_grade": qrels[r["qid"]].get(int(i), 0),
                         "explanation": ex.get(f"P{n}", "") if isinstance(ex, dict) else "",
                         "relevance": s.get("relevance"), "clarity": s.get("clarity"),
                         "usefulness": s.get("usefulness"), "faithful": s.get("faithful"),
                         "gen_latency_s": dt})
expl = pd.DataFrame(exp_rows)
expl.to_csv(f"{OUT}/explanations.csv", index=False)
expl.drop(columns=["relevance", "clarity", "usefulness", "faithful"]).assign(
    human_relevance="", human_clarity="", human_usefulness="", human_faithful="").to_csv(f"{OUT}/explanations_for_human_rating.csv", index=False)
for c in ["relevance", "clarity", "usefulness"]:
    expl[c] = pd.to_numeric(expl[c], errors="coerce")
expl["faithful_b"] = expl["faithful"].map(lambda v: str(v).lower() == "true")
exp_summary = {"n_explanations": int(len(expl)), "n_queries": int(expl.qid.nunique()),
               **{f"mean_{c}": float(expl[c].mean()) for c in ["relevance", "clarity", "usefulness"]},
               **{f"sd_{c}": float(expl[c].std()) for c in ["relevance", "clarity", "usefulness"]},
               "faithful_pct": float(100 * expl["faithful_b"].mean()),
               "mean_relevance_when_item_relevant(grade2)": float(expl[expl.judged_grade == 2]["relevance"].mean()),
               "mean_relevance_when_item_not_relevant(grade0)": float(expl[expl.judged_grade == 0]["relevance"].mean()) if (expl.judged_grade == 0).any() else None,
               "mean_generation_latency_s": float(expl.drop_duplicates("qid")["gen_latency_s"].mean())}
save_json(exp_summary, "explanation_summary.json"); exp_summary

# %% [markdown]
# ## 12. Figures and worked examples

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 10, "figure.dpi": 150})
COL = {"Popularity": "#B0B0B0", "BM25": "#8DA0CB", "Dense": "#66C2A5", "Dense+Intent": "#E5C494",
       "Full": "#FC8D62", "Full−Budget": "#E78AC3", "Full−Category": "#A6D854"}

ci = pd.DataFrame(cis)
for lvl in ["strict", "lenient"]:
    d = ci[ci.level == lvl].set_index("system").reindex(SYSTEMS)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.bar(d.index, d["NDCG@10_mean"], yerr=[d["NDCG@10_mean"] - d["ci_low"], d["ci_high"] - d["NDCG@10_mean"]],
           color=[COL[s] for s in d.index], capsize=4)
    ax.set_ylabel("NDCG@10"); ax.set_title(f"NDCG@10 by system ({lvl} relevance), 95% bootstrap CI")
    plt.xticks(rotation=20, ha="right"); plt.tight_layout(); plt.savefig(f"{OUT}/figures/fig_ndcg10_{lvl}.png"); plt.close()

d = pq[pq.level == "strict"].pivot_table(index="complexity", columns="system", values="NDCG@10").reindex(
    index=["simple", "use_case", "multi_constraint"], columns=["BM25", "Dense", "Dense+Intent", "Full"])
d.plot(kind="bar", figsize=(7, 3.6), color=[COL[c] for c in d.columns])
plt.ylabel("NDCG@10"); plt.title("NDCG@10 by query complexity (strict)"); plt.xticks(rotation=0)
plt.tight_layout(); plt.savefig(f"{OUT}/figures/fig_by_complexity.png"); plt.close()

d = pq[(pq.level == "strict") & (pq.source == "synthetic")].pivot_table(index="category", columns="system", values="NDCG@10").reindex(
    columns=["BM25", "Dense", "Full"])
d.plot(kind="barh", figsize=(7, 5), color=[COL[c] for c in d.columns])
plt.xlabel("NDCG@10"); plt.title("NDCG@10 by product category (synthetic queries, strict)")
plt.tight_layout(); plt.savefig(f"{OUT}/figures/fig_by_category.png"); plt.close()

m = main.loc["strict"][["P@5", "P@10", "R@10", "NDCG@10", "MRR"]].reindex(["BM25", "Dense", "Dense+Intent", "Full"])
m.T.plot(kind="bar", figsize=(7.5, 3.6), color=[COL[c] for c in m.index])
plt.title("All metrics (strict relevance)"); plt.xticks(rotation=0); plt.tight_layout()
plt.savefig(f"{OUT}/figures/fig_all_metrics.png"); plt.close()

fig, ax = plt.subplots(figsize=(5.5, 3))
ax.bar(["Relevance", "Clarity", "Usefulness"], [exp_summary["mean_relevance"], exp_summary["mean_clarity"], exp_summary["mean_usefulness"]],
       color="#FC8D62"); ax.set_ylim(0, 5); ax.set_ylabel("Mean rating (1–5)")
ax.set_title(f"Explanation quality (n={exp_summary['n_explanations']}); faithful {exp_summary['faithful_pct']:.0f}%")
plt.tight_layout(); plt.savefig(f"{OUT}/figures/fig_explanations.png"); plt.close()

# worked examples
with open(f"{OUT}/examples.md", "w") as f:
    for qid in list(queries[queries.source == "manual"].qid[18:23]) + list(queries[queries.complexity == "multi_constraint"].qid[:3]):
        r = queries.set_index("qid").loc[qid]
        f.write(f"## {qid}: {r['query']}\nIntent: `{json.dumps(intents[qid])}`\n\n")
        for s in ["BM25", "Dense", "Full"]:
            f.write(f"**{s}**\n")
            for i in runs[qid][s][:3]:
                it = cat_df.iloc[i]
                pr = f"${it['price']:.2f}" if pd.notna(it["price"]) else "n/a"
                f.write(f"- [{qrels[qid].get(i, 0)}] {it['title'][:110]} ({it['top_category']}, {pr})\n")
            f.write("\n")
        e = expl[expl.qid == qid]
        for _, x in e.iterrows():
            f.write(f"> Explanation #{x['rank']}: {x['explanation']}\n\n")
print(open(f"{OUT}/examples.md").read()[:3000])

# %%
# Package results (LLM cache excluded to keep it small)
save_json({"llm_calls_worker_new": llm.calls, "llm_calls_judge_new": judge.calls,
           "pipeline_model_usage": dict(llm.used), "judge_model_usage": dict(judge.used),
           "finished": time.strftime("%Y-%m-%d %H:%M")}, "run_info.json")
zname = "outputs.zip"
with zipfile.ZipFile(zname, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(OUT):
        for fn in files:
            if not (fn.startswith("llm_cache") or fn.endswith(".npy")):
                z.write(os.path.join(root, fn), os.path.relpath(os.path.join(root, fn), os.path.dirname(OUT) or "."))
print("Done →", zname)
if not DRY_RUN and "google.colab" in sys.modules:
    from google.colab import files
    files.download(zname)
