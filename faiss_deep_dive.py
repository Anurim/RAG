"""
FAISS from first vector to a small RAG. Needs no API key.

    pip install faiss-cpu numpy
    python faiss_deep_dive.py

Each numbered part can be read and run by itself after part 1.
"""
import json
import re
import time
import zlib
from pathlib import Path

import faiss
import numpy as np

SIZE, COUNT, K = 128, 50_000, 10  # numbers per vector, how many vectors, results wanted


def title(text):
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


# 1. MAKE TEST DATA -------------------------------------------------------------
# FAISS wants a 2-D array of float32: one row per vector
title("1. Data: 50,000 vectors in loose, overlapping groups")
rng = np.random.default_rng(1)
topics = rng.normal(size=(500, SIZE))


def make(n):
    return (topics[rng.integers(0, 500, n)] + rng.normal(0, 1.6, (n, SIZE))).astype("float32")


data, questions = make(COUNT), make(200)
# Scale every vector to length 1. Then inner product = cosine similarity
faiss.normalize_L2(data)
faiss.normalize_L2(questions)
print("data:", data.shape, data.dtype, "| length of the first vector:",
      round(float(np.linalg.norm(data[0])), 3))


# 2. EXACT SEARCH ---------------------------------------------------------------
title("2. IndexFlatIP: compare with everything. Always right, and our answer key")
flat = faiss.IndexFlatIP(SIZE)  # IP = inner product. IndexFlatL2 uses distance instead
flat.add(data)
scores, ids = flat.search(questions, K)  # many questions in one call
print("result shape:", ids.shape, "= 200 questions x 10 results")
print("first question, ids:   ", ids[0][:4])
print("first question, scores:", scores[0][:4].round(3), "(higher is closer)")
truth = ids


def size_mb(index):
    return len(faiss.serialize_index(index)) / 1e6


def measure(name, index, **settings):
    """Recall = the share of the true top 10 that the index found."""
    for key, value in settings.items():
        faiss.ParameterSpace().set_index_parameter(index, key, value)
    index.search(questions[:5], K)  # warm up
    start = time.perf_counter()
    for q in questions:  # one at a time, as in a live app
        index.search(q[None], K)
    ms = (time.perf_counter() - start) / len(questions) * 1000
    _, found = index.search(questions, K)
    recall = np.mean([len(set(a) & set(b)) / K for a, b in zip(found, truth)])
    label = name + "".join(f" {k}={v}" for k, v in settings.items())
    print(f"{label:<38}{recall:>8.1%}{ms:>10.3f} ms{size_mb(index):>9.1f} MB")


HEADER = f"{'index':<38}{'recall':>8}{'time':>13}{'size':>12}"


# 3. IVF: OPEN ONLY THE NEAREST GROUPS -------------------------------------------
title("3. IVF: groups the vectors, then searches only the nearest groups")
groups = 256
ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(SIZE), SIZE, groups, faiss.METRIC_INNER_PRODUCT)
print("trained yet?", ivf.is_trained, "- it must learn the groups before you can add")
ivf.train(data)  # k-means finds the centre of each group
ivf.add(data)
print(HEADER)
for nprobe in (1, 4, 16, 64):  # nprobe = how many groups to open
    measure("IVF", ivf, nprobe=nprobe)


# 4. HNSW: FOLLOW LINKS BETWEEN NEIGHBOURS ----------------------------------------
title("4. HNSW: a graph of neighbours. No training, fast, but more memory")
hnsw = faiss.IndexHNSWFlat(SIZE, 32, faiss.METRIC_INNER_PRODUCT)  # 32 = links per vector
hnsw.hnsw.efConstruction = 100  # effort while building. Set it BEFORE add
start = time.perf_counter()
hnsw.add(data)
print(f"built in {time.perf_counter() - start:.1f}s")
print(HEADER)
for ef in (16, 64, 256):  # efSearch = how many candidates to keep while walking
    measure("HNSW", hnsw, efSearch=ef)


# 5. COMPRESSION ------------------------------------------------------------------
title("5. Quantization: store a smaller copy of each vector")
print(f"original: {SIZE} numbers x 4 bytes = {SIZE * 4} bytes for each vector")
sq8 = faiss.IndexScalarQuantizer(SIZE, faiss.ScalarQuantizer.QT_8bit,
                                 faiss.METRIC_INNER_PRODUCT)  # 1 byte per number: 4x smaller
pq = faiss.IndexPQ(SIZE, 32, 8, faiss.METRIC_INNER_PRODUCT)   # 32 pieces, 1 byte each: 16x
print(HEADER)
measure("Flat (no compression)", flat)
for name, index in (("SQ8, 4x smaller", sq8), ("PQ32, 16x smaller", pq)):
    index.train(data)
    index.add(data)
    measure(name, index)


# 6. COMPRESS, THEN CHECK THE ORIGINALS -----------------------------------------------
title("6. Re-check: find 100 with the small copies, then re-rank with the originals")
refined = faiss.IndexRefineFlat(pq, faiss.swig_ptr(data))
print(HEADER)
for factor in (1, 4, 10):  # look at 10 x factor candidates
    refined.k_factor = factor
    measure(f"PQ32 + re-check {K * factor}", refined)
print("The size above includes the originals. They can also be kept on disk.")


# 7. THE SHORTCUT FOR BUILDING INDEXES ----------------------------------------------
title("7. index_factory: describe the index in a few letters")
print(HEADER)
for recipe, settings in (("IVF256,Flat", {"nprobe": 16}), ("IVF256,SQ8", {"nprobe": 16}),
                         ("IVF256,PQ32", {"nprobe": 16}), ("HNSW32", {"efSearch": 64})):
    index = faiss.index_factory(SIZE, recipe, faiss.METRIC_INNER_PRODUCT)
    index.train(data)
    index.add(data)
    measure(recipe, index, **settings)


# 8. YOUR OWN IDS, UPDATES AND DELETES --------------------------------------------------
title("8. IndexIDMap2: your own ids, with updates and deletes")
store = faiss.IndexIDMap2(faiss.IndexFlatIP(SIZE))
store.add_with_ids(data[:5], np.array([101, 102, 103, 104, 105], dtype="int64"))
print("nearest to vector 103:", store.search(data[2:3], 1)[1][0])
store.remove_ids(np.array([103], dtype="int64"))
print("after deleting 103:   ", store.search(data[2:3], 1)[1][0], "| left:", store.ntotal)
store.add_with_ids(data[2:3], np.array([103], dtype="int64"))  # update = delete + add
print("after adding it back: ", store.search(data[2:3], 1)[1][0])


# 9. FILTERS -------------------------------------------------------------------------------
title("9. Filters: FAISS knows only ids, so YOU work out which ids are allowed")
country = rng.choice(["UAE", "India", "UK"], COUNT, p=[0.01, 0.49, 0.5])
allowed = np.flatnonzero(country == "UAE").astype("int64")
only = faiss.SearchParameters(sel=faiss.IDSelectorBatch(allowed))
_, before = flat.search(questions[:1], K, params=only)
_, everything = flat.search(questions[:1], K)
after = [i for i in everything[0] if country[i] == "UAE"]
print(f"only 1% of the data is UAE. Filter DURING search: {len(before[0])} results")
print(f"filter AFTER search: {len(after)} results - this is the post-filtering problem")


# 10. ONLY GOOD MATCHES -----------------------------------------------------------------------
title("10. range_search: everything above a score, instead of a fixed top 10")
limits, scores, ids = flat.range_search(questions[:3], 0.3)
for q in range(3):
    print(f"question {q}: {limits[q + 1] - limits[q]} vectors score above 0.3")


# 11. SAVE AND LOAD -------------------------------------------------------------------------------
title("11. Save and load: FAISS does not do this by itself")
faiss.write_index(ivf, "my_index.faiss")
loaded = faiss.read_index("my_index.faiss")
loaded.nprobe = ivf.nprobe = 16
same = np.array_equal(loaded.search(questions, K)[1], ivf.search(questions, K)[1])
print(f"file size {Path('my_index.faiss').stat().st_size / 1e6:.1f} MB | same results: {same}")


# 12. MISTAKES THAT EVERYONE MAKES --------------------------------------------------------------------
title("12. Common mistakes")
raw = make(2000) * rng.uniform(0.2, 5, (2000, 1)).astype("float32")  # different lengths
wrong = faiss.IndexFlatIP(SIZE)
wrong.add(raw)
unit = raw.copy()
faiss.normalize_L2(unit)
right = faiss.IndexFlatIP(SIZE)
right.add(unit)
overlap = np.mean([len(set(a) & set(b)) / K for a, b in zip(
    wrong.search(questions, K)[1], right.search(questions, K)[1])])
print(f"forgot to normalize: only {overlap:.0%} of the results are right. There is NO error")
untrained = faiss.index_factory(SIZE, "IVF16,Flat")
try:
    untrained.add(data[:100])
except RuntimeError:
    print("forgot to train:     error, so you notice")
try:
    flat.search(np.zeros((1, 64), "float32"), 1)
except AssertionError:
    print("wrong vector size:   error. Usually two different embedding models were used")
small = faiss.IndexFlatIP(SIZE)
small.add(data[:3])
print("fewer than k results:", small.search(questions[:1], 5)[1][0], "- skip the -1 values")


# 13. A SMALL VECTOR DATABASE AND RAG ------------------------------------------------------------------------
title("13. End to end: a tiny vector database with text, filters, saving, and RAG")


def embed(texts, size=512):
    """Shared words stand in for meaning, so this runs without a key. In a real project use
    an embedding model here, such as embed() and embed_query() in embeddings.py."""
    vectors = np.full((len(texts), size), 1e-3, dtype="float32")
    for row, text in zip(vectors, texts):
        for word in re.findall(r"\w{3,}", text.lower()):
            row[zlib.crc32(word.rstrip("s").encode()) % size] += 1
    faiss.normalize_L2(vectors)
    return vectors


class TinyVectorDB:
    """What a real vector database adds around FAISS: text, metadata, filters and saving."""

    def __init__(self, size=512):
        self.index, self.rows, self.next_id = (
            faiss.IndexIDMap2(faiss.IndexFlatIP(size)), {}, 0)

    def add(self, rows):
        ids = np.arange(self.next_id, self.next_id + len(rows), dtype="int64")
        self.index.add_with_ids(embed([r["text"] for r in rows]), ids)
        self.rows.update(zip(ids.tolist(), rows))
        self.next_id += len(rows)

    def delete(self, **where):
        ids = self._match(where)
        self.index.remove_ids(np.array(ids, dtype="int64"))
        for i in ids:
            del self.rows[i]

    def _match(self, where):
        return [i for i, r in self.rows.items() if all(r.get(k) == v for k, v in where.items())]

    def search(self, question, k=3, **where):
        ids = self._match(where)
        if not ids:
            return []
        only = faiss.SearchParameters(sel=faiss.IDSelectorBatch(np.array(ids, "int64")))
        scores, found = self.index.search(embed([question]), min(k, len(ids)), params=only)
        return [(float(s), self.rows[int(i)]) for s, i in zip(scores[0], found[0]) if i >= 0]

    def save(self, name):
        faiss.write_index(self.index, f"{name}.faiss")
        Path(f"{name}.json").write_text(json.dumps([self.next_id, self.rows]), encoding="utf-8")

    @classmethod
    def load(cls, name):
        db = cls()
        db.index = faiss.read_index(f"{name}.faiss")
        db.next_id, rows = json.loads(Path(f"{name}.json").read_text(encoding="utf-8"))
        db.rows = {int(i): r for i, r in rows.items()}
        return db


db = TinyVectorDB()
db.add([
    {"text": "Managers in the UAE have a notice period of 60 days.", "country": "UAE"},
    {"text": "Managers in India have a notice period of 90 days.", "country": "India"},
    {"text": "Travel must be approved by a manager before booking.", "country": "UAE"},
    {"text": "Employees in the UAE get 22 days of paid leave.", "country": "UAE"},
])
db.save("tiny")
db = TinyVectorDB.load("tiny")
question = "What is the notice period for managers?"
print("no filter: ", [r["text"] for _, r in db.search(question, 2)])
hits = db.search(question, 2, country="UAE")
print("UAE only:  ", [r["text"] for _, r in hits])
context = "\n".join(f"[{n}] {r['text']}" for n, (_, r) in enumerate(hits, 1))
print("\nThe prompt you would send to the LLM:\n"
      f"Answer only from this text and cite the number.\n{context}\nQuestion: {question}")
db.delete(country="India")
print("\nafter deleting India:", db.index.ntotal, "rows left")

for name in ("my_index.faiss", "tiny.faiss", "tiny.json"):
    Path(name).unlink()  # remove the files this demo made
