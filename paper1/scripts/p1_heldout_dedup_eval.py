"""Paper 1 v3 -- held-out sets (Joplin, Nepal, Queensland) evaluated FULL and DEDUPLICATED.

The held-out test files are fixed by their source datasets and contain posts that are exact or
near duplicates (TF-IDF cos >= 0.8, paper1/scripts/p1_textdup.py) of training posts
(retweets in the original data). The deduplicated numbers are the ones the paper reports.
All held-out posts are text-only, so the prediction is the model's text path.

Usage: python paper1/scripts/p1_heldout_dedup_eval.py --config <run.yaml> --output <out.json>
"""
import sys, json, argparse, glob
from pathlib import Path
import numpy as np
import yaml
from sklearn.metrics import accuracy_score, f1_score

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_fusion import FusionPredictor          # noqa: E402
from shortcut_tokens import strip_keywords          # noqa: E402
from p1_textdup import norm, max_sim, NEAR_DUP      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    pdir = Path(cfg['PATHS']['PROCESSED_DATA'])
    trv = []
    for s in ('train', 'val'):
        trv += json.load(open(pdir / 'splits_preprocessed' / f'{s}.json', encoding='utf-8'))
    ref = sorted({norm(x['text']) for x in trv})
    P = FusionPredictor(config_path=a.config)
    classes = list(P.disaster_classes)
    res = {'config': a.config, 'near_dup_threshold': NEAR_DUP}
    for f in sorted(glob.glob(str(pdir / 'cross_event_test' / '*.json'))):
        name = Path(f).stem
        items = [x for x in json.load(open(f, encoding='utf-8'))
                 if (x.get('text') or '').strip() and x.get('disaster_type') in classes]
        y = np.array([classes.index(x['disaster_type']) for x in items])
        sim = max_sim([norm(x['text']) for x in items], ref)
        keep = sim < NEAR_DUP
        r = {'n': len(items), 'n_dedup': int(keep.sum()), 'n_removed': int((~keep).sum())}
        for field in ('original', 'stripped'):
            txt = [x['text'] if field == 'original' else strip_keywords(x['text']) for x in items]
            pr = P.predict([{'text': t, 'image_path': None} for t in txt], batch_size=32, text_only=True)
            yhat = np.array([classes.index(p['predicted_class']) if 'predicted_class' in p
                             else int(np.argmax([p['all_probabilities'][c] for c in classes])) for p in pr])
            for sub, m in (('full', np.ones(len(y), bool)), ('dedup', keep)):
                r[f'{field}_{sub}'] = {
                    'accuracy': float(accuracy_score(y[m], yhat[m])) if m.any() else None,
                    'f1_macro': float(f1_score(y[m], yhat[m], average='macro', labels=list(range(len(classes))),
                                               zero_division=0)) if m.any() else None}
        res[name] = r
        print(name, {k: (v if not isinstance(v, dict) else round(v['accuracy'] or 0, 4)) for k, v in r.items()})
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.output, 'w', encoding='utf-8'), indent=2)


if __name__ == '__main__':
    main()
