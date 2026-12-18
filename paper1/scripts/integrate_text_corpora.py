"""
Integrate CrisisMMD + ACL_ICWSM 2018 + ISCRAM 2013 into a unified 5-class corpus.

Classes:
  earthquake — CrisisMMD (Iraq-Iran, Mexico) + ACL_ICWSM Nepal 2015
  flood      — CrisisMMD (Sri Lanka) + ACL_ICWSM Queensland 2013
  wildfire   — CrisisMMD (California)
  hurricane  — CrisisMMD (Harvey, Irma, Maria)
  tornado    — ISCRAM 2013 Joplin (NEW in v2)

A stratified 20% hold-out of the Joplin tornado samples is also saved
separately as a cross-event test set (mirrors the ACL_ICWSM test-set pattern).

Usage:
    python paper1/scripts/integrate_text_corpora.py
    python paper1/scripts/integrate_text_corpora.py --output-dir data/processed_v2
    python paper1/scripts/integrate_text_corpora.py --config paper1/config/config_v2.yaml
"""

import sys
import csv
import json
import argparse
import random
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.model_selection import train_test_split


def load_config_defaults(config_path: str | None) -> dict:
    if not config_path:
        return {}
    import yaml

    with open(config_path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f) or {}

    paths = cfg.get('PATHS', {})
    sources = cfg.get('DATA_SOURCES', {})
    splits = cfg.get('SPLITS', {})
    return {
        'output_dir': paths.get('PROCESSED_DATA', 'data/processed_v2'),
        'v1_data_dir': paths.get('PROCESSED_DATA_V1', 'data/processed_balanced'),
        'acl_dir': sources.get('ACL_ICWSM_DIR',
                               'ACL_ICWSM_2018_datasets/ACL_ICWSM_2018_datasets'),
        'iscram_dir': sources.get(
            'ISCRAM2013_DIR',
            'ACL_ICWSM_2018_datasets/ISCRAM2013/ISCRAM2013_dataset/Joplin_2011_labeled_data',
        ),
        'iscram_holdout': splits.get('ISCRAM_TEST_HOLDOUT', 0.20),
        'seed': splits.get('RANDOM_SEED', 42),
    }


# ---------------------------------------------------------------------------
# ACL_ICWSM loader (unchanged from v1 integrate_acl_icwsm.py)
# ---------------------------------------------------------------------------

def load_acl_icwsm_data(acl_dir: Path) -> list[dict]:
    """Load ACL_ICWSM 2018 Nepal + Queensland datasets -> earthquake / flood."""
    samples = []

    for nepal_file in (acl_dir / 'nepal' / '2015_Nepal_Earthquake_train.tsv', acl_dir / 'nepal' / '2015_Nepal_Earthquake_dev.tsv'):
     if nepal_file.exists():
         print(f"  Loading {nepal_file} ...")
         with open(nepal_file, encoding='utf-8', errors='ignore') as f:
             for i, line in enumerate(f):
                 if i == 0:
                     continue
                 parts = line.strip().split('\t')
                 if len(parts) >= 3:
                     tweet_id, text, label = parts[0], parts[1], parts[2]
                     if label.lower() == 'relevant':
                         samples.append({
                             'text': text,
                             'disaster_type': 'earthquake',
                             'image_path': None,
                             'has_image': False,
                             'tweet_id': tweet_id,
                             'source': 'ACL_ICWSM_Nepal_Earthquake',
                         })
     else:
         print(f"  WARNING: {nepal_file} not found, skipping.")

    for qld_file in (acl_dir / 'queensland' / '2013_Queensland_Floods_train.tsv', acl_dir / 'queensland' / '2013_Queensland_Floods_dev.tsv'):
     if qld_file.exists():
         print(f"  Loading {qld_file} ...")
         with open(qld_file, encoding='utf-8', errors='ignore') as f:
             for i, line in enumerate(f):
                 if i == 0:
                     continue
                 parts = line.strip().split('\t')
                 if len(parts) >= 3:
                     tweet_id, text, label = parts[0], parts[1], parts[2]
                     if label.lower() == 'relevant':
                         samples.append({
                             'text': text,
                             'disaster_type': 'flood',
                             'image_path': None,
                             'has_image': False,
                             'tweet_id': tweet_id,
                             'source': 'ACL_ICWSM_Queensland_Floods',
                         })
     else:
         print(f"  WARNING: {qld_file} not found, skipping.")

    return samples


def load_acl_icwsm_test_sets(acl_dir: Path) -> dict[str, list[dict]]:
    """Load the held-out ACL_ICWSM test sets for cross-event eval."""
    test_sets = {}

    for fname, cls, key in [
        ('2015_Nepal_Earthquake_test.tsv', 'earthquake', 'nepal'),
        ('2013_Queensland_Floods_test.tsv', 'flood', 'queensland'),
    ]:
        subdir = 'nepal' if 'Nepal' in fname else 'queensland'
        fp = acl_dir / subdir / fname
        samples = []
        if fp.exists():
            with open(fp, encoding='utf-8', errors='ignore') as f:
                for i, line in enumerate(f):
                    if i == 0:
                        continue
                    parts = line.strip().split('\t')
                    if len(parts) >= 3:
                        tweet_id, text, label = parts[0], parts[1], parts[2]
                        if label.lower() == 'relevant':
                            samples.append({
                                'text': text,
                                'disaster_type': cls,
                                'image_path': None,
                                'has_image': False,
                                'tweet_id': tweet_id,
                                'source': f'ACL_ICWSM_{key}_test',
                            })
        test_sets[key] = samples
    return test_sets


# ---------------------------------------------------------------------------
# ISCRAM 2013 loader (new for v2)
# ---------------------------------------------------------------------------

def load_iscram2013_data(iscram_dir: Path, holdout_ratio: float = 0.20,
                         seed: int = 42) -> tuple[list[dict], list[dict]]:
    """
    Load Joplin 2011 tornado tweets from ISCRAM 2013 CrowdFlower CSVs.

    Returns:
        train_samples: tornado tweets for main corpus (1 - holdout_ratio)
        test_samples:  held-out tornado tweets for cross-event eval
    """
    seen_texts: set[str] = set()
    all_tornado: list[dict] = []

    def _add(text: str, source_tag: str) -> None:
        text = text.strip()
        if text and len(text) >= 10 and text not in seen_texts:
            seen_texts.add(text)
            all_tornado.append({
                'text': text,
                'disaster_type': 'tornado',
                'image_path': None,
                'has_image': False,
                'tweet_id': None,
                'source': f'ISCRAM2013_Joplin_{source_tag}',
            })

    # Task 1 file: pick rows where choose_one contains "Informative"
    t1_file = iscram_dir / '01_personal-informative-other' / 'a131709.csv'
    if t1_file.exists():
        print(f"  Loading {t1_file} ...")
        with open(t1_file, encoding='utf-8', errors='ignore') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if 'informative' in row.get('choose_one', '').lower():
                    text = row.get('tweet', row.get('text', '')).strip()
                    _add(text, 'task1_informative')
    else:
        print(f"  WARNING: {t1_file} not found, skipping Task 1 file.")

    # Task 2 file: all rows are already informative tornado tweets
    t2_file = iscram_dir / '02_informative_caution-infosrc-donation-damage-other' / 'a121571.csv'
    if t2_file.exists():
        print(f"  Loading {t2_file} ...")
        with open(t2_file, encoding='utf-8', errors='ignore') as f:
            reader = csv.DictReader(f)
            for row in reader:
                text = row.get('text', row.get('tweet', '')).strip()
                _add(text, 'task2_informative')
    else:
        print(f"  WARNING: {t2_file} not found, skipping Task 2 file.")

    print(f"  Unique tornado tweets loaded: {len(all_tornado)}")

    # Stratified holdout — all are the same class so just random split
    random.seed(seed)
    np.random.seed(seed)
    if len(all_tornado) == 0:
        return [], []

    train_tornado, test_tornado = train_test_split(
        all_tornado,
        test_size=holdout_ratio,
        random_state=seed,
    )
    print(f"  Tornado train: {len(train_tornado)}, holdout test: {len(test_tornado)}")
    return train_tornado, test_tornado


# ---------------------------------------------------------------------------
# CrisisMMD loader
# ---------------------------------------------------------------------------

def load_crisismmd_data(processed_dir: Path) -> list[dict]:
    """Load CrisisMMD v1 processed splits (train + val + test combined)."""
    samples = []
    for candidate in ('splits_preprocessed', 'splits_balanced', 'splits'):
        splits_dir = processed_dir / candidate
        if splits_dir.exists():
            for split_file in ['train.json', 'val.json', 'test.json']:
                fp = splits_dir / split_file
                if fp.exists():
                    print(f"  Loading {fp} ...")
                    with open(fp, encoding='utf-8') as f:
                        for item in json.load(f):
                            item['source'] = item.get('source', 'CrisisMMD')
                            # v1 splits already contain the ACL_ICWSM tweets; those are
                            # loaded separately below, so keep CrisisMMD records only
                            # (bug in v2: every ACL tweet appeared twice).
                            if item['source'] == 'CrisisMMD':
                                samples.append(item)
            break
    return samples


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def print_distribution(samples: list[dict], label: str) -> None:
    counts = Counter(s['disaster_type'] for s in samples)
    total = len(samples)
    print(f"\n  {label} ({total} samples):")
    for cls in sorted(counts):
        pct = 100 * counts[cls] / total
        print(f"    {cls:12s}: {counts[cls]:5d} ({pct:5.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Integrate CrisisMMD + ACL_ICWSM + ISCRAM 2013 -> 5-class corpus'
    )
    parser.add_argument('--config', help='Optional YAML config; runbook compatibility')
    parser.add_argument('--output-dir', default='data/processed_v3',
                        help='Output directory for v2 splits (default: data/processed_v2)')
    parser.add_argument('--v1-data-dir', default='data/processed_balanced',
                        help='Path to v1 CrisisMMD processed splits')
    parser.add_argument('--acl-dir',
                        default='ACL_ICWSM_2018_datasets/ACL_ICWSM_2018_datasets',
                        help='Path to ACL_ICWSM dataset root')
    parser.add_argument('--iscram-dir',
                        default='ACL_ICWSM_2018_datasets/ISCRAM2013/ISCRAM2013_dataset/Joplin_2011_labeled_data',
                        help='Path to ISCRAM 2013 Joplin labeled data directory')
    parser.add_argument('--iscram-holdout', type=float, default=0.20,
                        help='Fraction of Joplin tornado tweets held out for cross-event test')
    parser.add_argument('--seed', type=int, default=42)
    config_args, _ = parser.parse_known_args()
    if config_args.config:
        parser.set_defaults(**load_config_defaults(config_args.config))
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    print('=' * 70)
    print('INTEGRATION: CrisisMMD + ACL_ICWSM 2018 + ISCRAM 2013 --> 5 classes')
    print('=' * 70)

    # ── Step 1: Load all sources ──────────────────────────────────────────
    print('\n[STEP 1] Loading datasets ...')

    crisismmd = load_crisismmd_data(Path(args.v1_data_dir))
    acl_samples = load_acl_icwsm_data(Path(args.acl_dir))
    acl_test_sets = load_acl_icwsm_test_sets(Path(args.acl_dir))
    iscram_train, iscram_test = load_iscram2013_data(
        Path(args.iscram_dir), args.iscram_holdout, args.seed
    )

    print(f"\n  CrisisMMD samples : {len(crisismmd)}")
    print(f"  ACL_ICWSM train   : {len(acl_samples)}")
    print(f"  ISCRAM 2013 train : {len(iscram_train)}")
    print(f"  ISCRAM 2013 test  : {len(iscram_test)}  (cross-event holdout)")

    # ── Step 2: Distributions before/after ──────────────────────────────
    print_distribution(crisismmd, 'CrisisMMD v1 (baseline)')
    # ACL train and dev files share a few tweet IDs: keep the first occurrence only
    _seen_ids, _acl = set(), []
    for s_ in acl_samples:
        if s_['tweet_id'] in _seen_ids:
            continue
        _seen_ids.add(s_['tweet_id'])
        _acl.append(s_)
    print(f"  ACL duplicate tweet IDs removed: {len(acl_samples) - len(_acl)}")
    acl_samples = _acl
    combined_all = crisismmd + acl_samples + iscram_train
    print_distribution(combined_all, 'Combined before re-split')

    # ── Step 3: Stratified 70/10/20 split ────────────────────────────────
    print('\n[STEP 3] Creating stratified 70/10/20 splits ...')
    # Group-aware stratified split: records with the same normalised text (multi-image
    # CrisisMMD tweets, retweets) always land in the same split, so no test text is
    # also a training text.
    # Near-duplicate-aware: texts with TF-IDF cosine >= 0.8 (nested retweets, re-shared
    # headlines) are clustered and a whole cluster goes to one split (paper1/scripts/p1_textdup.py).
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from p1_textdup import norm as _norm, near_dup_clusters, image_hashes, near_dup_image_pairs
    _cid = near_dup_clusters([_norm(s_['text']) for s_ in combined_all])
    # join clusters of posts sharing a near-identical image (same photo re-shared with other text)
    _par = {}
    def _f(a):
        _par.setdefault(a, a)
        while _par[a] != a:
            _par[a] = _par[_par[a]]; a = _par[a]
        return a
    _pairs = near_dup_image_pairs(image_hashes(combined_all))
    for _i, _j in _pairs:
        _a, _b = _f(_cid[_i]), _f(_cid[_j])
        if _a != _b:
            _par[_a] = _b
    _cid = [_f(c_) for c_ in _cid]
    print(f"  image near-duplicate pairs: {len(_pairs)}")
    groups = {}
    for s_, c_ in zip(combined_all, _cid):
        groups.setdefault(c_, []).append(s_)
    gkeys = sorted(groups)
    glabels = [groups[k][0]['disaster_type'] for k in gkeys]
    g_trval, g_test = train_test_split(gkeys, test_size=0.20, stratify=glabels,
                                       random_state=args.seed)
    trval_labels = [groups[k][0]['disaster_type'] for k in g_trval]
    g_train, g_val = train_test_split(g_trval, test_size=0.10 / 0.80, stratify=trval_labels,
                                      random_state=args.seed)
    train = [x for k in g_train for x in groups[k]]
    val = [x for k in g_val for x in groups[k]]
    test = [x for k in g_test for x in groups[k]]
    print(f"  groups: {len(gkeys)} near-duplicate clusters from {len(combined_all)} records")


    # ── Step 4: Save splits ───────────────────────────────────────────────
    print('\n[STEP 4] Saving splits ...')
    out = Path(args.output_dir) / 'splits_preprocessed'
    out.mkdir(parents=True, exist_ok=True)

    for name, data in [('train', train), ('val', val), ('test', test)]:
        fp = out / f'{name}.json'
        with open(fp, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"  Saved {fp}  ({len(data)} samples)")

    # ── Step 5: Save cross-event test sets ───────────────────────────────
    cross_event_dir = Path(args.output_dir) / 'cross_event_test'
    cross_event_dir.mkdir(parents=True, exist_ok=True)

    for key, samples in acl_test_sets.items():
        fp = cross_event_dir / f'{key}_test.json'
        with open(fp, 'w', encoding='utf-8') as f:
            json.dump(samples, f, indent=2, ensure_ascii=False)
        print(f"  Cross-event saved {fp}  ({len(samples)} samples)")

    fp = cross_event_dir / 'joplin_tornado_test.json'
    with open(fp, 'w', encoding='utf-8') as f:
        json.dump(iscram_test, f, indent=2, ensure_ascii=False)
    print(f"  Cross-event saved {fp}  ({len(iscram_test)} samples)")

    # ── Summary ───────────────────────────────────────────────────────────
    print('\n' + '=' * 70)
    print('INTEGRATION COMPLETE')
    print('=' * 70)
    print(f"  Splits    -> {out}/")
    print(f"  Cross-evt -> {cross_event_dir}/")
    print('\nNext steps:')
    print('  python paper1/scripts/build_text_ssl_corpus.py')
    print('  python paper1/scripts/pretrain_tapt.py')
    print('  python scripts/train_text_classifier.py --config paper1/config/config_v2.yaml')
    print('  python scripts/train_fusion_model.py    --config paper1/config/config_v2.yaml')


if __name__ == '__main__':
    main()
