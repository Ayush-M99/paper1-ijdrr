"""Primary-tags-only subset of the clean 5-class Incidents1M set (ablation).

Hard-links every image in data/incidents1m/5class_clean whose index entry has
src == 'primary' (i.e. excludes images labelled only via collapsed/damaged/burned)
into data/incidents1m/5class_primary/images/<class>/. No downloads.
"""
import json, os, collections
from pathlib import Path

SRC = Path('data/incidents1m/5class_clean')
DST = Path('data/incidents1m/5class_primary')
idx = json.load(open(SRC / 'index.json', encoding='utf-8'))
cnt = collections.Counter()
for e in idx:
    if e['src'] != 'primary':
        continue
    s = SRC / e['path']
    if not s.exists():
        continue
    d = DST / e['path']
    d.parent.mkdir(parents=True, exist_ok=True)
    if not d.exists():
        os.link(s, d)
    cnt[e['label']] += 1
json.dump({'per_class': cnt, 'total': sum(cnt.values())}, open(DST / 'stats.json', 'w'), indent=2)
print(dict(cnt), sum(cnt.values()))
