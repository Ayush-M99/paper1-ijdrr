r"""Build leave-one-event-out (LOEO) splits for Paper 1.

For each disaster type with >= 2 events, hold out one event at a time:
  test  = every post of the held-out event (from train+val+test of $P1_DATA),
          minus posts whose normalised text also occurs in the training pool,
          minus near-duplicates (TF-IDF cos >= NEAR_DUP-0.03 = 0.77, p1_textdup.py),
          minus posts whose photo is near-identical (dHash <= 4) to a photo of another event
  train/val = all other posts, per-post 90/10 per class (seed 42; NOT group-aware -- affects only
              checkpoint selection, never the held-out test)

Wildfire (California only) and tornado (Joplin only) have a single event, so they
stay in training for every fold and never appear as a held-out event.

Output: data/loeo/<event>/splits_preprocessed/{train,val,test}.json
        data/loeo/folds.json  (fold summary)
Run from repo root:  python paper1/scripts/build_loeo_splits.py
"""
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

SRC = Path(os.environ.get('P1_DATA', 'data/processed_v2')) / 'splits_preprocessed'
OUT = Path(os.environ.get('P1_LOEO_OUT', 'data/loeo'))
SEED = 42
VAL_FRAC = 0.10

FOLDS = {  # held-out event -> disaster type
    'hurricane_harvey': 'hurricane',
    'hurricane_irma': 'hurricane',
    'hurricane_maria': 'hurricane',
    'mexico_earthquake': 'earthquake',
    'iraq_iran_earthquake': 'earthquake',
    'ACL_ICWSM_Nepal_Earthquake': 'earthquake',
    'srilanka_floods': 'flood',
    'ACL_ICWSM_Queensland_Floods': 'flood',
}


def event_of(x):
    if x.get('event_name'):
        return x['event_name']
    m = re.search(r'data_image[/\\]([^/\\]+)', str(x.get('image_path')))
    return m.group(1) if m else x['source']


from p1_textdup import norm, max_sim, NEAR_DUP, image_hashes, image_near_dup_of  # noqa: E402  (single source of truth)


def main():
    pool = []
    for s in ('train', 'val', 'test'):
        pool += json.load(open(SRC / f'{s}.json', encoding='utf-8'))
    for x in pool:
        x['_event'] = event_of(x)
    ev_counts = Counter(x['_event'] for x in pool)
    for ev in FOLDS:
        assert ev in ev_counts, f'event {ev} not found; have {sorted(ev_counts)}'

    summary = {}
    for ev, dtype in FOLDS.items():
        held = [x for x in pool if x['_event'] == ev]
        rest = [x for x in pool if x['_event'] != ev]
        rest_texts = {norm(x['text']) for x in rest}
        cand = [x for x in held if norm(x['text']) not in rest_texts]
        sim = max_sim([norm(x['text']) for x in cand], sorted(rest_texts))
        test = [x for x, m in zip(cand, sim) if m < NEAR_DUP - 0.03]   # drop exact AND near duplicates
        img_dup = image_near_dup_of(image_hashes(test), image_hashes(rest))  # same photo in another event
        test = [x for x, d in zip(test, img_dup) if not d]

        by_cls = defaultdict(list)
        for x in rest:
            by_cls[x['disaster_type']].append(x)
        rng = random.Random(SEED)
        train, val = [], []
        for c in sorted(by_cls):
            items = by_cls[c][:]
            rng.shuffle(items)
            k = max(1, round(len(items) * VAL_FRAC))
            val += items[:k]
            train += items[k:]
        rng.shuffle(train)

        d = OUT / ev / 'splits_preprocessed'
        d.mkdir(parents=True, exist_ok=True)
        for name, data in (('train', train), ('val', val), ('test', test)):
            clean = [{k: v for k, v in x.items() if k != '_event'} for x in data]
            json.dump(clean, open(d / f'{name}.json', 'w', encoding='utf-8'), ensure_ascii=False)
        n_img = sum(1 for x in test if str(x.get('has_image')) == 'True')
        summary[ev] = {'type': dtype, 'held_posts': len(held), 'test': len(test),
                       'test_dups_removed': len(held) - len(test), 'test_with_image': n_img,
                       'train': len(train), 'val': len(val),
                       'train_class_counts': dict(Counter(x['disaster_type'] for x in train))}
        print(f'{ev:30s} {dtype:10s} test={len(test):5d} (dups -{len(held)-len(test)}, img {n_img})'
              f'  train={len(train)} val={len(val)}')
    json.dump(summary, open(OUT / 'folds.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
