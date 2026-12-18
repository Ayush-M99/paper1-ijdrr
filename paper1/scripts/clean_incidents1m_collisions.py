"""Remove Incidents1M images whose 8-char URL hash is shared by two different URLs.

Image filenames are sha256(url)[:8]; with ~290k URLs about 20 hashes collide, so a file can
carry one URL's pixels under another URL's label. Such files are deleted from the clean set.
Run after build_incidents1m_clean.py:  py -3.13 paper1/scripts/clean_incidents1m_collisions.py
"""
import hashlib, json
from collections import defaultdict
from pathlib import Path
urls = defaultdict(set)
for jf in ('eccv_train.json', 'eccv_val.json', 'multi_label_train.json', 'multi_label_val.json'):
    for v in json.load(open(f'data/incidents1m/raw/{jf}', encoding='utf-8')).values():
        u = (v.get('url') or '').strip()
        if u:
            urls[hashlib.sha256(u.encode()).hexdigest()[:8]].add(u)
bad = {h for h, s in urls.items() if len(s) > 1}
n = 0
for p in Path('data/incidents1m/5class_clean/images').glob('*/*.jpg'):
    if p.stem in bad:
        p.unlink(); n += 1
print(f'colliding hashes: {len(bad)}; files removed: {n}')

# Second pass: the same URL can carry several annotation entries that disagree (one marks the
# class tag 1, another 0). Keep a file only if some entry is positive for its class and no entry
# is negative for any of the class's tags.
import yaml
lm = yaml.safe_load(open('paper1/config/incidents1m_label_map.yaml'))
tags = {c: set(t) for c, t in lm.items()}
tags['tornado'] = {'tornado'}; tags['earthquake'] |= {'collapsed', 'damaged'}; tags['wildfire'] |= {'burned'}
ent = defaultdict(list)
for jf in ('eccv_train.json', 'eccv_val.json'):
    for v in json.load(open(f'data/incidents1m/raw/{jf}', encoding='utf-8')).values():
        u = (v.get('url') or '').strip()
        if u:
            ent[hashlib.sha256(u.encode()).hexdigest()[:8]].append(v.get('incidents', {}))
m = 0
for c, ts in tags.items():
    for p in Path(f'data/incidents1m/5class_clean/images/{c}').glob('*.jpg'):
        es = ent.get(p.stem, [])
        pos = any(e.get(t) == 1 for e in es for t in ts)
        neg = any(e.get(t) == 0 for e in es for t in ts)
        if not pos or neg:
            p.unlink(); m += 1
print(f'conflicting/non-positive annotations: files removed: {m}')
