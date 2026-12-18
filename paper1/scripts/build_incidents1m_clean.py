"""
Paper 1 -- rebuild the Incidents1M 4-class image set from POSITIVE labels only.

Bug fixed: ingest_incidents1m.py selected images whose incident tag merely *existed*
(entry['incidents'] holds 1 = positive, 0 = annotated as NOT that incident). About 57%
of data/incidents1m/4class/ were confirmed negatives (40% earthquake, 56% flood,
56% wildfire, 70% hurricane), i.e. wrong training labels.

Rules here:
  * a tag counts only if its value is 1;
  * primary tags (incidents1m_label_map.yaml) decide the class; an image whose positive
    primary tags map to two or more classes is dropped as ambiguous;
  * if no primary tag is positive, secondary tags are used:
        collapsed, damaged -> earthquake      burned -> wildfire
    (an image with a positive primary tag is never relabelled by a secondary tag).
    "damaged"/"collapsed" are not earthquake-specific; their share is logged so the
    effect can be reported.
  * tornado (Incidents1M tag 'tornado') is a 5th primary class;
  * images already on disk (anywhere under 4class/images/) are hard-linked into place;
    only missing ones are downloaded.

Output: data/incidents1m/5class_clean/images/<class>/<urlhash>.jpg, index.json, stats.json
Run (repo root): py -3.13 paper1/scripts/build_incidents1m_clean.py --workers 16
"""
import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from ingest_incidents1m import _download_one  # noqa: E402

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger(__name__)

PRIORITY = ['earthquake', 'flood', 'wildfire', 'hurricane', 'tornado']
EXTRA_PRIMARY = {'tornado': 'tornado'}   # 5th class, matches the 5-class text task
SECONDARY = {'collapsed': 'earthquake', 'damaged': 'earthquake', 'burned': 'wildfire'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw-dir', default='data/incidents1m/raw')
    ap.add_argument('--old-dir', default='data/incidents1m/4class/images')
    ap.add_argument('--out-dir', default='data/incidents1m/5class_clean')
    ap.add_argument('--reuse-dirs', nargs='*', default=['data/incidents1m/4class_clean/images'])
    ap.add_argument('--label-map', default='paper1/config/incidents1m_label_map.yaml')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--timeout', type=int, default=10)
    ap.add_argument('--no-download', action='store_true')
    a = ap.parse_args()

    lm = yaml.safe_load(open(a.label_map))
    tag2cls = {t: c for c, ts in lm.items() for t in ts}
    tag2cls.update(EXTRA_PRIMARY)
    old = Path(a.old_dir)
    on_disk = {p.stem: p for p in old.glob('*/*.jpg')}
    for rd in a.reuse_dirs:
        for p in Path(rd).glob('*/*.jpg'):
            on_disk.setdefault(p.stem, p)
    log.info(f'existing images on disk: {len(on_disk):,}')
    # URLs the first ingest already tried and failed (in its index, not on disk): skip
    old_idx = Path(a.old_dir).parent / 'index.json'
    dead = set()
    if old_idx.exists():
        for x in json.load(open(old_idx, encoding='utf-8')):
            h = hashlib.sha256(x['url'].encode()).hexdigest()[:8]
            if h not in on_disk:
                dead.add(x['url'])
    log.info(f'known-dead URLs from first ingest: {len(dead):,}')

    out = Path(a.out_dir)
    index, seen, why = [], set(), Counter()
    for jf in ('eccv_train.json', 'eccv_val.json'):
        for key, e in json.load(open(Path(a.raw_dir) / jf, encoding='utf-8')).items():
            url = (e.get('url') or '').strip()
            if not url or url in seen:
                continue
            pos = [t for t, v in e.get('incidents', {}).items() if v == 1]
            prim = {tag2cls[t] for t in pos if t in tag2cls}
            if len(prim) > 1:
                why['ambiguous_primary'] += 1
                continue
            if prim:
                label, src = prim.pop(), 'primary'
            else:
                sec = [SECONDARY[t] for t in pos if t in SECONDARY]
                if not sec:
                    continue
                label = next(c for c in PRIORITY if c in sec)
                src = 'secondary:' + ','.join(sorted(t for t in pos if t in SECONDARY))
            seen.add(url)
            h = hashlib.sha256(url.encode()).hexdigest()[:8]
            index.append({'url': url, 'label': label, 'source_key': key, 'src': src,
                          'path': f'images/{label}/{h}.jpg', 'hash': h})
    log.info(f'index: {len(index):,} positives  {dict(Counter(x["label"] for x in index))}')
    log.info(f'skipped: {dict(why)}')

    linked, todo = 0, []
    for x in index:
        dest = out / x['path']
        if dest.exists():
            linked += 1
            continue
        src = on_disk.get(x['hash'])
        if src is not None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src, dest)
            except OSError:
                shutil.copy2(src, dest)
            linked += 1
        elif x['url'] in dead:
            why['known_dead_url'] += 1
        else:
            todo.append(x)
    log.info(f'reused from disk: {linked:,}   known-dead skipped: {why["known_dead_url"]:,}'
             f'   to download: {len(todo):,}')

    ok = fail = 0
    if todo and not a.no_download:
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futs = [pool.submit(_download_one, x, out, a.timeout) for x in todo]
            for i, f in enumerate(as_completed(futs), 1):
                if f.result()[1]:
                    ok += 1
                else:
                    fail += 1
                if i % 2000 == 0 or i == len(todo):
                    log.info(f'  [{i:,}/{len(todo):,}] ok={ok:,} fail={fail:,}')

    final = [x for x in index if (out / x['path']).exists()]
    stats = {
        'positives_indexed': len(index), 'on_disk_final': len(final),
        'reused': linked, 'downloaded': ok, 'download_failed': fail,
        'skipped': dict(why),
        'per_class': dict(Counter(x['label'] for x in final)),
        'per_class_from_secondary': dict(Counter(x['label'] for x in final
                                                 if x['src'] != 'primary')),
        'secondary_tag_counts': dict(Counter(x['src'] for x in final if x['src'] != 'primary')),
    }
    json.dump(final, open(out / 'index.json', 'w'), indent=1)
    json.dump(stats, open(out / 'stats.json', 'w'), indent=2)
    log.info(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
