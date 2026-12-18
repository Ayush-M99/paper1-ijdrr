r"""Break down Paper 1 hard-split errors by CrisisMMD's own image annotations.

Joins per-sample predictions (models/paper1_v3/preds/dedup_<run>_preds.json (v3; 'dedup_' prefix kept, v3 has one test set), written by
evaluate_hard_split.py --dump-preds) with CrisisMMD v2 annotations (image_info:
informative / not_informative; image_damage: severe / mild / little_or_none) and reports,
per factorial config (mean over seeds), the accuracy of each mode on image posts split by
annotation, plus the share of errors predicted as 'hurricane'.

Output: models/paper1_v3/image_error_analysis.json (+ printed table)
Run from repo root:  python paper1/scripts/p1_image_error_analysis.py
"""
import csv
import glob
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

ANN_DIR = Path('data/raw/CrisisMMD/CrisisMMD_v2.0/CrisisMMD_v2.0/annotations')
PRED_DIR = Path('models/paper1_v3/preds')
OUT = Path('models/paper1_v3/image_error_analysis.json')
MODES = ['text_only_stripped', 'fusion_stripped', 'fusion_original']


def key(p):
    m = re.search(r'data_image[/\\](.+)$', str(p))
    return m.group(1).replace('\\', '/').lower() if m else None


def load_ann():
    ann = {}
    for f in ANN_DIR.glob('*_final_data.tsv'):
        with open(f, encoding='utf-8', errors='replace', newline='') as fh:
            for r in csv.DictReader(fh, delimiter='\t'):
                k = key(r['image_path'])
                if k:
                    ann[k] = {'info': r['image_info'] or 'nan',
                              'damage': r['image_damage'] if r['image_damage'] not in ('', 'nan') else 'unlabelled'}
    return ann


def acc(rows, mode):
    return 100 * sum(r[mode] == r['label'] for r in rows) / len(rows) if rows else float('nan')


def main():
    ann = load_ann()
    per_cfg = defaultdict(lambda: defaultdict(list))
    coverage = {}
    for f in sorted(PRED_DIR.glob('dedup_*_preds.json')):
        run = re.match(r'dedup_(.+)_s\d+_preds\.json', f.name).group(1)
        rows = json.load(open(f, encoding='utf-8'))
        img = [r for r in rows if r.get('image_path')]
        for r in img:
            a = ann.get(key(r['image_path']))
            r['info'] = a['info'] if a else 'missing'
            r['damage'] = a['damage'] if a else 'missing'
        coverage[f.name] = {'image_posts': len(img), 'unmatched': sum(r['info'] == 'missing' for r in img)}
        groups = {'all_image': img}
        for g in ('informative', 'not_informative'):
            groups[f'info={g}'] = [r for r in img if r['info'] == g]
        for g in ('severe_damage', 'mild_damage', 'little_or_no_damage'):
            groups[f'damage={g}'] = [r for r in img if r['damage'] == g]
        for c in sorted({r['label'] for r in img}):
            for g in ('informative', 'not_informative'):
                groups[f'{c}|info={g}'] = [r for r in img if r['label'] == c and r['info'] == g]
        for gname, g in groups.items():
            for m in MODES:
                per_cfg[run][f'{gname}|{m}'].append(acc(g, m))
            per_cfg[run][f'{gname}|n'].append(len(g))
        wrong = [r for r in img if r['fusion_stripped'] != r['label']]
        per_cfg[run]['err_to_hurricane_share'].append(
            100 * sum(r['fusion_stripped'] == 'hurricane' for r in wrong) / max(len(wrong), 1))

    summary = {run: {k: {'mean': round(st.mean(v), 2), 'sd': round(st.stdev(v), 2) if len(v) > 1 else 0.0, 'n_seeds': len(v)}
                     for k, v in d.items()} for run, d in per_cfg.items()}
    OUT.write_text(json.dumps({'coverage': coverage, 'summary': summary}, indent=2))

    for run, d in summary.items():
        print(f'\n== {run} (seeds={d["all_image|n"]["n_seeds"]})  errors->hurricane: {d["err_to_hurricane_share"]["mean"]:.1f}%')
        for g in ['all_image', 'info=informative', 'info=not_informative',
                  'damage=severe_damage', 'damage=mild_damage', 'damage=little_or_no_damage']:
            print(f'  {g:28s} n={d[g + "|n"]["mean"]:7.0f}  ' +
                  '  '.join(f'{m}={d[f"{g}|{m}"]["mean"]:5.1f}' for m in MODES))
    print('\ncoverage:', coverage)


if __name__ == '__main__':
    main()
