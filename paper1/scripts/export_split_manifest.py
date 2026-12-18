r"""Paper 1 -- export (or check) the exact data splits as ID-only manifests.

The manifests let anyone rebuild the same splits from the original datasets without us
redistributing tweet text or images (CrisisMMD / ACL-ICWSM / ISCRAM terms, Twitter terms,
third-party image copyright).

Row key per post:
  CrisisMMD        tweet id + '|' + image file name   (a tweet can carry several images)
  ACL/ICWSM        tweet id
  ISCRAM 2013      'sha1:' + first 16 hex of sha1(text)   (the dataset has no tweet ids)

Files written to --out (gzip CSV):
  corpus_v3.csv.gz            set (train/val/test/heldout_<name>), source, event, class, key
  loeo_v3.csv.gz              fold, set, source, event, class, key     (8 events + zero-shot wildfire)
  incidents1m_5class.csv.gz   class, tag_source (primary/secondary), file, url   (images actually used)

  python paper1/scripts/export_split_manifest.py --out data/splits          # export
  python paper1/scripts/export_split_manifest.py --check data/splits        # compare local data to released manifests
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path

DATA = Path('data/processed_v3')
LOEO = Path('data/loeo_v3')
INC = Path('data/incidents1m/5class_clean')


def key_of(r):
    src = r.get('source', '')
    if src == 'CrisisMMD':
        img = str(r.get('image_path') or '').replace('\\', '/').rsplit('/', 1)[-1]
        return f"{r['id']}|{img}"
    tid = str(r.get('tweet_id') or r.get('id') or '')
    if tid and tid != 'None':
        return tid
    return 'sha1:' + hashlib.sha1(str(r.get('text', '')).encode('utf-8')).hexdigest()[:16]


def event_of(r):
    return r.get('event_name') or r.get('source', '')


def corpus_rows():
    rows = []
    for s in ('train', 'val', 'test'):
        for r in json.load(open(DATA / 'splits_preprocessed' / f'{s}.json', encoding='utf-8')):
            rows.append((s, r.get('source', ''), event_of(r), r['disaster_type'], key_of(r)))
    for f in sorted((DATA / 'cross_event_test').glob('*.json')):
        for r in json.load(open(f, encoding='utf-8')):
            rows.append((f'heldout_{f.stem}', r.get('source', ''), event_of(r), r['disaster_type'], key_of(r)))
    return ['set', 'source', 'event', 'class', 'key'], rows


def loeo_rows():
    rows = []
    for d in sorted(p for p in LOEO.iterdir() if (p / 'splits_preprocessed').is_dir()):
        for s in ('train', 'val', 'test'):
            for r in json.load(open(d / 'splits_preprocessed' / f'{s}.json', encoding='utf-8')):
                rows.append((d.name, s, r.get('source', ''), event_of(r), r['disaster_type'], key_of(r)))
    return ['fold', 'set', 'source', 'event', 'class', 'key'], rows


def inc_rows():
    rows = [(x['label'], x.get('src', ''), x['path'], x['url'])
            for x in json.load(open(INC / 'index.json', encoding='utf-8')) if (INC / x['path']).exists()]
    return ['class', 'tag_source', 'file', 'url'], sorted(rows)


TABLES = {'corpus_v3': corpus_rows, 'loeo_v3': loeo_rows, 'incidents1m_5class': inc_rows}


def write(path, header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(header)
    w.writerows(rows)
    with gzip.GzipFile(path, 'wb', mtime=0) as g:      # mtime=0: identical bytes on re-export
        g.write(buf.getvalue().encode('utf-8'))


def read(path):
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as g:
        r = list(csv.reader(g))
    return r[0], [tuple(x) for x in r[1:]]


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--out')
    g.add_argument('--check')
    a = ap.parse_args()
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        for name, fn in TABLES.items():
            h, rows = fn()
            write(out / f'{name}.csv.gz', h, rows)
            print(f'{name}: {len(rows)} rows -> {out / (name + ".csv.gz")}')
        return
    bad = 0
    for name, fn in TABLES.items():
        h, mine = fn()
        h2, ref = read(Path(a.check) / f'{name}.csv.gz')
        mc, rc = sorted(mine), sorted(ref)
        same = h == h2 and mc == rc
        print(f'{name}: local {len(mine)} rows, released {len(ref)} rows -> {"IDENTICAL" if same else "DIFFERENT"}')
        if not same:
            bad += 1
            ms, rs = set(mc), set(rc)
            print(f'   only local: {len(ms - rs)}   only released: {len(rs - ms)}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
