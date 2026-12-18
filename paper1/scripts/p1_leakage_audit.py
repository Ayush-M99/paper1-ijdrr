"""Paper 1 v3 -- leakage audit (text + image), beyond the exact-text gate.

Checks, all train/val -> test direction (and held-out sets, and LOEO events):
  T1  tweet-id overlap
  T2  exact normalised-text overlap (should be 0 for the main split)
  T3  near-duplicate text: TF-IDF (word 1-2gram) cosine >= 0.9 / >= 0.8
  I1  identical image bytes (md5) across splits
  I2  near-duplicate image: 64-bit dHash, Hamming <= 4
  I3  Incidents1M (encoder pretraining images) vs CrisisMMD test images (md5 + dHash)
  L1  LOEO: for each held-out event, exact + near-dup text and dHash image overlap with the other events
Writes models/paper1_v3/leakage_audit.json. Read-only on data.
"""
import json, re, sys, glob, hashlib, os, collections
from pathlib import Path
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, 'paper1/scripts')
from build_loeo_splits import norm, event_of  # same normalisation as the split

D = Path('data/processed_v3')
OUT = Path('models/paper1_v3/leakage_audit.json')
INC = Path('data/incidents1m/5class_clean/images')


def load(p):
    return json.load(open(p, encoding='utf-8'))


def img_file(p):
    if not p:
        return None
    p = str(p).replace('\\', '/')
    if os.path.isfile(p):
        return p
    hits = glob.glob(p + '.*')
    return hits[0] if hits else None


def hashes(path):
    try:
        from PIL import Image
        b = open(path, 'rb').read()
        md5 = hashlib.md5(b).hexdigest()
        im = Image.open(path).convert('L').resize((9, 8))
        a = np.asarray(im, dtype=np.int16)
        bits = (a[:, 1:] > a[:, :-1]).flatten()
        dh = int(''.join('1' if x else '0' for x in bits), 2)
        return path, md5, dh
    except Exception:
        return path, None, None


def hash_all(paths, procs=6):
    with Pool(procs) as pool:
        return {p: (m, h) for p, m, h in pool.imap_unordered(hashes, paths, chunksize=64) if m}


def near_img(test_h, train_h, thr=4):
    """count test hashes with some train hash within Hamming thr"""
    if not test_h or not train_h:
        return 0
    tr = np.array(train_h, dtype=np.uint64)
    n = 0
    for t in test_h:
        x = np.bitwise_xor(tr, np.uint64(t))
        if np.bitwise_count(x).min() <= thr:
            n += 1
    return n


def near_text(test_txt, train_txt):
    from sklearn.feature_extraction.text import TfidfVectorizer
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    v.fit(train_txt + test_txt)
    A, B = v.transform(test_txt), v.transform(train_txt)
    mx = np.zeros(len(test_txt))
    for i in range(0, len(test_txt), 500):
        s = (A[i:i + 500] @ B.T).max(axis=1).toarray().ravel()
        mx[i:i + 500] = s
    return mx


def main():
    tr = load(D / 'splits_preprocessed/train.json') + load(D / 'splits_preprocessed/val.json')
    te = load(D / 'splits_preprocessed/test.json')
    held = {Path(f).stem: load(f) for f in sorted(glob.glob(str(D / 'cross_event_test/*.json')))}
    R = {}

    def text_block(test, train, name):
        ids_tr = {str(x.get('id')) for x in train if x.get('id')}
        n_tr = {norm(x['text']) for x in train}
        ex = sum(norm(x['text']) in n_tr for x in test)
        idov = sum(str(x.get('id')) in ids_tr for x in test if x.get('id'))
        mx = near_text([norm(x['text']) for x in test], list(n_tr))
        R[name] = {'n_test': len(test), 'T1_id_overlap': idov, 'T2_exact_text': ex,
                   'T3_cos>=0.9': int((mx >= 0.9).sum()), 'T3_cos>=0.8': int((mx >= 0.8).sum())}
        ex_i = np.argsort(-mx)[:5]
        R[name]['T3_top_examples'] = [(round(float(mx[i]), 3), test[i]['text'][:90]) for i in ex_i]
        print(name, {k: v for k, v in R[name].items() if k != 'T3_top_examples'}, flush=True)

    text_block(te, tr, 'main_test_vs_trainval')
    for k, v in held.items():
        text_block(v, tr, f'heldout_{k}_vs_trainval')

    # ---- images ----
    allrec = tr + te
    paths = sorted({img_file(x.get('image_path')) for x in allrec if x.get('image_path')} - {None})
    print('hashing CrisisMMD images:', len(paths), flush=True)
    H = hash_all(paths)
    def hs(recs):
        out = []
        for x in recs:
            f = img_file(x.get('image_path')) if x.get('image_path') else None
            if f in H:
                out.append(H[f])
        return out
    htr, hte = hs(tr), hs(te)
    md5_tr = {m for m, _ in htr}
    R['main_images'] = {'n_test_images': len(hte),
                        'I1_md5_overlap': sum(m in md5_tr for m, _ in hte),
                        'I2_dhash<=4_overlap': near_img([h for _, h in hte], [h for _, h in htr])}
    print('main_images', R['main_images'], flush=True)

    # ---- LOEO ----
    pool = tr + te
    ev = collections.defaultdict(list)
    for x in pool:
        ev[event_of(x)].append(x)
    R['loeo'] = {}
    for e, recs in sorted(ev.items()):
        rest = [x for x in pool if event_of(x) != e]
        n_rest = {norm(x['text']) for x in rest}
        ex = sum(norm(x['text']) in n_rest for x in recs)
        mx = near_text([norm(x['text']) for x in recs], list(n_rest))
        hr, he = hs(rest), hs(recs)
        md5r = {m for m, _ in hr}
        R['loeo'][e] = {'n': len(recs), 'exact_text': ex, 'cos>=0.9': int((mx >= 0.9).sum()),
                        'img_md5': sum(m in md5r for m, _ in he),
                        'img_dhash<=4': near_img([h for _, h in he], [h for _, h in hr])}
        print('loeo', e, R['loeo'][e], flush=True)

    # ---- Incidents1M vs CrisisMMD test ----
    if INC.exists():
        ipaths = [str(p) for p in INC.rglob('*.jpg')]
        print('hashing Incidents1M images:', len(ipaths), flush=True)
        IH = hash_all(ipaths)
        imd5 = {m for m, _ in IH.values()}
        idh = [h for _, h in IH.values()]
        R['incidents1m_vs_crisismmd_test'] = {
            'n_inc': len(IH), 'I3_md5': sum(m in imd5 for m, _ in hte),
            'I3_dhash<=4': near_img([h for _, h in hte], idh)}
        # within-Incidents1M duplicates (affects the encoder's own val accuracy only)
        c = collections.Counter(idh)
        R['incidents1m_internal_dup_images'] = int(sum(v - 1 for v in c.values() if v > 1))
        print('incidents1m', R['incidents1m_vs_crisismmd_test'], 'internal exact-dhash dups',
              R['incidents1m_internal_dup_images'], flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(R, open(OUT, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
