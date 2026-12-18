r"""Paper 1 -- zero-shot wildfire fold (late-fusion probe).

Wildfire has a single CrisisMMD event (california_wildfires), so the LOEO folds never
hold it out. Here we hold it out anyway: the fusion model is trained with NO wildfire
posts at all, and the held-out wildfire posts are the test set. The fusion head and text
branch cannot predict an unseen class; only the Incidents1M image classifier (61k
wildfire images) can. This measures whether late fusion recovers a class absent from
CrisisMMD training. Same procedure as build_loeo_splits.py (dedup vs training pool,
90/10 stratified train/val, seed 42).

Output: data/loeo/california_wildfires_zs/splits_preprocessed/{train,val,test}.json
Run from repo root:  python paper1/scripts/build_wildfire_zeroshot_split.py
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_loeo_splits import SRC, OUT, SEED, VAL_FRAC, event_of, norm  # noqa: E402
from p1_textdup import max_sim, NEAR_DUP, image_hashes, image_near_dup_of  # noqa: E402

EV, NAME = 'california_wildfires', 'california_wildfires_zs'

pool = []
for s in ('train', 'val', 'test'):
    pool += json.load(open(SRC / f'{s}.json', encoding='utf-8'))
held = [x for x in pool if event_of(x) == EV]
rest = [x for x in pool if event_of(x) != EV]
assert held and not any(x['disaster_type'] == 'wildfire' for x in rest)
rest_texts = {norm(x['text']) for x in rest}
test = [x for x in held if norm(x['text']) not in rest_texts]
_sim = max_sim([norm(x['text']) for x in test], sorted(rest_texts))
test = [x for x, m in zip(test, _sim) if m < NEAR_DUP - 0.03]          # near-duplicate text
_dup = image_near_dup_of(image_hashes(test), image_hashes(rest))
test = [x for x, d_ in zip(test, _dup) if not d_]                       # same photo elsewhere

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

d = OUT / NAME / 'splits_preprocessed'
d.mkdir(parents=True, exist_ok=True)
for n, data in (('train', train), ('val', val), ('test', test)):
    json.dump(data, open(d / f'{n}.json', 'w', encoding='utf-8'), ensure_ascii=False)
info = {'type': 'wildfire', 'held_posts': len(held), 'test': len(test),
        'test_with_image': sum(1 for x in test if str(x.get('has_image')) == 'True'),
        'train': len(train), 'val': len(val),
        'train_class_counts': dict(Counter(x['disaster_type'] for x in train))}
json.dump(info, open(OUT / f'{NAME}.json', 'w'), indent=2)
print(NAME, info)
