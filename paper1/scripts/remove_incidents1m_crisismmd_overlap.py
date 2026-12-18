"""Remove Incidents1M images that are the same photo as ANY CrisisMMD image.

Incidents1M was scraped from the web and contains some 2017 disaster photos that are also
CrisisMMD tweet images. The image encoder is pre-trained on Incidents1M, so such photos
would leak test images into the encoder (main test, LOEO held-out events, late fusion).
Rule: byte-identical (md5) or dHash Hamming <= IMG_NEAR_DUP (paper1/scripts/p1_textdup.py).
Against ALL CrisisMMD images (not only the test split) because LOEO tests on every event.

Writes data/incidents1m/5class_clean/_dhash.json (cache) and
       data/incidents1m/5class_clean/removed_crisismmd_overlap.json (what was removed).
"""
import json, sys, hashlib
from pathlib import Path
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_textdup import dhash, image_hashes, IMG_NEAR_DUP, _DEGENERATE, img_file  # noqa: E402

INC = Path('data/incidents1m/5class_clean')
D = Path('data/processed_v3/splits_preprocessed')


def _h(p):
    try:
        return p, hashlib.md5(open(p, 'rb').read()).hexdigest(), dhash(p)
    except Exception:
        return p, None, None


def main():
    recs = [x for s in ('train', 'val', 'test') for x in json.load(open(D / f'{s}.json', encoding='utf-8'))]
    c_dh = [h for h in image_hashes(recs) if h is not None]
    c_md5 = set()
    for x in recs:
        f = img_file(x.get('image_path')) if x.get('image_path') else None
        if f:
            c_md5.add(hashlib.md5(open(f, 'rb').read()).hexdigest())
    C = np.array(sorted(set(c_dh)), dtype=np.uint64)
    print('CrisisMMD images:', len(c_md5), 'distinct dHash:', len(C), flush=True)

    cache_f = INC / '_dhash.json'
    cache = json.load(open(cache_f)) if cache_f.exists() else {}
    files = [str(p).replace('\\', '/') for p in (INC / 'images').rglob('*') if p.is_file()]
    todo = [f for f in files if f not in cache]
    with Pool(6) as pool:
        for p, m, h in pool.imap_unordered(_h, todo, chunksize=64):
            cache[p] = [m, h]
    json.dump(cache, open(cache_f, 'w'))

    removed = []
    for f in files:
        m, h = cache.get(f, [None, None])
        hit = m in c_md5
        if not hit and h is not None and h not in _DEGENERATE:
            hit = int(np.bitwise_count(np.bitwise_xor(C, np.uint64(h))).min()) <= IMG_NEAR_DUP
        if hit:
            removed.append(f)
    for f in removed:
        Path(f).unlink()
        cache.pop(f, None)
    json.dump(cache, open(cache_f, 'w'))
    prev = INC / 'removed_crisismmd_overlap.json'
    old = json.load(open(prev)) if prev.exists() else []
    json.dump(sorted(set(old) | set(removed)), open(prev, 'w'), indent=1)
    by_cls = {}
    for f in removed:
        c = Path(f).parent.name
        by_cls[c] = by_cls.get(c, 0) + 1
    print(f'Incidents1M files checked: {len(files)}; removed (same photo as a CrisisMMD image): {len(removed)} {by_cls}')


if __name__ == '__main__':
    main()
