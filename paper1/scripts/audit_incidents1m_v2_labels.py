r"""Paper 1 -- audit the labels of the ORIGINAL (v2) Incidents1M 4-class image folder.

The v2 ingest (paper1/scripts/ingest_incidents1m.py) kept an image for class C whenever a C-mapped incident tag
merely existed in the annotation, ignoring that Incidents1M stores 1 = positive and 0 = annotated as NOT that
incident. This script measures, for every image file still on disk in data/incidents1m/4class/images/<C>/, whether
its annotation for the class's mapped tags is positive (any value 1) or only negative (all 0).

Output: models/paper1_v3/incidents1m_v2_label_audit.json (read by p1_tables.py for the pitfall section).
Run (repo root):  py -3.13 paper1/scripts/audit_incidents1m_v2_labels.py
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

OLD = Path('data/incidents1m/4class')
RAW = Path('data/incidents1m/raw')
OUT = Path('models/paper1_v3/incidents1m_v2_label_audit.json')

lm = yaml.safe_load(open('paper1/config/incidents1m_label_map.yaml', encoding='utf-8'))
tags_of = {c: set(ts) for c, ts in lm.items()}

# annotations by source key (eccv_train / eccv_val keys are '<incident>/<file>.jpg')
ann = {}
for jf in ('eccv_train.json', 'eccv_val.json'):
    ann.update(json.load(open(RAW / jf, encoding='utf-8')))

# file path -> (class, source key) from the v2 index; only files still on disk are audited
on_disk = {p.as_posix().split('4class/')[-1] for p in (OLD / 'images').glob('*/*')}
stat = defaultdict(Counter)
seen = set()
for x in json.load(open(OLD / 'index.json', encoding='utf-8')):
    p = x['path']
    if p not in on_disk or p in seen:
        continue
    seen.add(p)
    c = x['label']
    e = ann.get(x['source_key'])
    if e is None:
        stat[c]['no_annotation'] += 1
        continue
    vals = [v for t, v in e.get('incidents', {}).items() if t in tags_of.get(c, ())]
    stat[c]['positive' if 1 in vals else ('negative' if vals else 'no_class_tag')] += 1

res = {'note': 'v2 4-class folder; positive = annotated 1 for a tag mapped to the folder class; '
               'negative = class tags present but all annotated 0 (confirmed NOT that incident)',
       'per_class': {c: dict(s) for c, s in sorted(stat.items())}}
tot = Counter()
for s in stat.values():
    tot.update(s)
res['total'] = dict(tot)
n = sum(tot.values())
res['negative_share'] = tot['negative'] / n if n else None
for c, s in sorted(stat.items()):
    k = sum(s.values())
    res['per_class'][c]['negative_share'] = s['negative'] / k if k else None
OUT.parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(OUT, 'w', encoding='utf-8'), indent=2)
print(json.dumps(res, indent=2))
