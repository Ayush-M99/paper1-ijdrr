"""Paper 1 -- single source of truth for text normalisation and near-duplicate detection.

Used by the corpus split (integrate_text_corpora.py), LOEO splits (build_loeo_splits.py),
the data gate (p1_v3_checks.py) and the leakage audit. Never redefine locally.

norm():      lowercase, drop URLs, every 'RT @user:' (nested retweets), @mentions, punctuation.
NEAR_DUP:    TF-IDF (word 1-2gram, sublinear tf) cosine >= 0.8 counts as the same post
             (re-shared headlines, '#cnn' prefixes, punctuation variants).
"""
import re
import numpy as np

NEAR_DUP = 0.8


def norm(t):
    t = re.sub(r'https?://\S+|\bURL\b', ' ', str(t).lower())
    t = re.sub(r'\brt\s+@?\w+:?', ' ', t)          # every retweet marker, not only the first
    t = re.sub(r'@\w+|\buser\b', ' ', t)
    return re.sub(r'[^a-z0-9#]+', ' ', t).strip()


def _vec(texts):
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(texts)


def max_sim(query, ref, chunk=500):
    """for each query text, max cosine to any ref text (normalised texts expected)"""
    if not query or not ref:
        return np.zeros(len(query))
    v = _vec(query + ref)
    A, B = v.transform(query), v.transform(ref)
    out = np.zeros(len(query))
    for i in range(0, len(query), chunk):
        out[i:i + chunk] = (A[i:i + chunk] @ B.T).max(axis=1).toarray().ravel()
    return out


def near_dup_clusters(texts, thr=NEAR_DUP - 0.03, chunk=1000):   # margin: IDF differs from check-time fit
    """union-find over unique texts; returns list cluster_id per input text"""
    uniq = sorted(set(texts))
    pos = {t: i for i, t in enumerate(uniq)}
    parent = list(range(len(uniq)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    X = _vec(uniq).transform(uniq)
    for i in range(0, len(uniq), chunk):
        S = (X[i:i + chunk] @ X.T).tocoo()
        for r, c, s in zip(S.row, S.col, S.data):
            r += i
            if s >= thr and r < c:
                ra, rc = find(r), find(c)
                if ra != rc:
                    parent[ra] = rc
    return [find(pos[t]) for t in texts]


# ---------------------------------------------------------------- images
# Same photo re-shared by different tweets (resized / recompressed) must not cross splits.
# 64-bit dHash; Hamming <= IMG_NEAR_DUP counts as the same image. Degenerate hashes
# (blank / single-colour images: 0 or all ones) are ignored so they cannot chain clusters.
IMG_NEAR_DUP = 4
_HCACHE = 'data/processed_v3/_image_dhash.json'
_DEGENERATE = {0, (1 << 64) - 1}


def img_file(p):
    import os, glob
    if not p:
        return None
    p = str(p).replace('\\', '/')
    if os.path.isfile(p):
        return p
    hits = glob.glob(p + '.*')
    return hits[0] if hits else None


def dhash(path):
    from PIL import Image
    try:
        a = np.asarray(Image.open(path).convert('L').resize((9, 8)), dtype=np.int16)
    except Exception:
        return None
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int(''.join('1' if b else '0' for b in bits), 2)


def image_hashes(records):
    """dHash per record (None if no/unreadable image); cached by file path."""
    import json, os, warnings
    warnings.filterwarnings('ignore')
    cache = json.load(open(_HCACHE)) if os.path.exists(_HCACHE) else {}
    out, dirty = [], False
    for x in records:
        f = img_file(x.get('image_path')) if x.get('image_path') else None
        if f is None:
            out.append(None); continue
        if f not in cache:
            cache[f] = dhash(f); dirty = True
        h = cache[f]
        out.append(None if h is None or h in _DEGENERATE else h)
    if dirty:
        os.makedirs(os.path.dirname(_HCACHE), exist_ok=True)
        json.dump(cache, open(_HCACHE, 'w'))
    return out


def near_dup_image_pairs(hashes, thr=IMG_NEAR_DUP):
    """index pairs (i<j) whose image hashes are within Hamming thr"""
    idx = [i for i, h in enumerate(hashes) if h is not None]
    H = np.array([hashes[i] for i in idx], dtype=np.uint64)
    pairs = []
    for a in range(len(idx)):
        d = np.bitwise_count(np.bitwise_xor(H[a + 1:], H[a]))
        for b in np.nonzero(d <= thr)[0]:
            pairs.append((idx[a], idx[a + 1 + b]))
    return pairs


def image_near_dup_of(query_h, ref_h, thr=IMG_NEAR_DUP):
    """bool per query: image within thr of any ref image"""
    R = np.array([h for h in ref_h if h is not None], dtype=np.uint64)
    out = []
    for h in query_h:
        out.append(h is not None and len(R) > 0 and int(np.bitwise_count(np.bitwise_xor(R, np.uint64(h))).min()) <= thr)
    return np.array(out, dtype=bool)
