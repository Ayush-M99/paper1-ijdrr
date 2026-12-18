r"""Paper 1 -- zero-shot CLIP baseline (no training on any of our data).

Model: openai/clip-vit-large-patch14 (fixed before any result was seen).
Classes: earthquake, flood, wildfire, hurricane, tornado.
Prompts (fixed a priori, averaged per class in CLIP's normalised embedding space):
    "a photo of a {c}.", "a photo of the aftermath of a {c}.",
    "a picture of {c} damage.", "a news photo of a {c}."
Scoring: softmax(logit_scale * cos(x, class_embedding)) over the 5 classes.
  image  : CLIP image embedding of the post's photo (image posts only)
  text   : CLIP text embedding of the post text (truncated to 77 tokens), compared with the
           same class embeddings, for three versions of the text: original, original-rule
           stripped (scripts/shortcut_tokens.py), strict-rule stripped (paper1/scripts/p1_strict_strip.py)
  mean   : 0.5 * image + 0.5 * text on image posts; text alone on posts without a photo
Evaluated on: the v3 main test set and the test set of every leave-one-event-out fold
(data/loeo_v3/<event>/splits_preprocessed/test.json). CLIP never sees any of our training data,
so every event is unseen to it.

Output: models/paper1_v3/clip_zeroshot.json
Run:    py -3.13 paper1/scripts/p1_clip_zeroshot.py [--max-per-set N] [--out PATH]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(HERE))
from shortcut_tokens import strip_keywords        # noqa: E402  original rule (unchanged, shared with P2)
from p1_strict_strip import strict_strip           # noqa: E402  strict rule (P1 only)

MODEL = 'openai/clip-vit-large-patch14'
CLASSES = ['earthquake', 'flood', 'wildfire', 'hurricane', 'tornado']
TEMPLATES = ['a photo of a {}.', 'a photo of the aftermath of a {}.',
             'a picture of {} damage.', 'a news photo of a {}.']
SETS = {'main': ROOT / 'data/processed_v3/splits_preprocessed/test.json'}
for ev in ['hurricane_harvey', 'hurricane_irma', 'hurricane_maria', 'mexico_earthquake', 'iraq_iran_earthquake',
           'ACL_ICWSM_Nepal_Earthquake', 'srilanka_floods', 'ACL_ICWSM_Queensland_Floods', 'california_wildfires_zs']:
    SETS[ev] = ROOT / f'data/loeo_v3/{ev}/splits_preprocessed/test.json'


def metrics(y, p):
    pred = p.argmax(1)
    return {'accuracy': round(float(accuracy_score(y, pred)), 4),
            'f1_macro': round(float(f1_score(y, pred, average='macro', zero_division=0)), 4),
            'n': int(len(y)),
            'pred_counts': {CLASSES[k]: int((pred == k).sum()) for k in range(len(CLASSES))}}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'models/paper1_v3/clip_zeroshot.json'))
    ap.add_argument('--max-per-set', type=int, default=None, help='smoke testing only')
    a = ap.parse_args()
    from transformers import CLIPModel, CLIPProcessor
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = CLIPModel.from_pretrained(MODEL).eval().to(dev)
    proc = CLIPProcessor.from_pretrained(MODEL)
    scale = float(model.logit_scale.exp())

    def text_emb(texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            t = proc(text=[x if x.strip() else ' ' for x in texts[i:i + bs]], return_tensors='pt',
                     padding=True, truncation=True, max_length=77).to(dev)
            e = model.get_text_features(**t)
            e = e if torch.is_tensor(e) else e.pooler_output
            out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu())
        return torch.cat(out)

    cls = torch.stack([text_emb([t.format(c) for t in TEMPLATES]).mean(0) for c in CLASSES])
    cls = torch.nn.functional.normalize(cls, dim=-1)

    def probs(emb):
        return torch.softmax(scale * emb @ cls.T, dim=1).numpy()

    res = {'model': MODEL, 'templates': TEMPLATES, 'classes': CLASSES, 'logit_scale': scale, 'sets': {}}
    for name, fp in SETS.items():
        if not fp.exists():
            print(f'[skip] {name}: {fp} missing', flush=True)
            continue
        rows = [r for r in json.load(open(fp, encoding='utf-8'))
                if (r.get('text') or '').strip() and r.get('disaster_type') in CLASSES]
        if a.max_per_set:
            rows = rows[:a.max_per_set]
        y = np.array([CLASSES.index(r['disaster_type']) for r in rows])
        # image probabilities for posts whose photo loads
        P_img = np.full((len(rows), len(CLASSES)), np.nan)
        idx = [i for i, r in enumerate(rows) if r.get('image_path')]
        for b in range(0, len(idx), 32):
            ok, ims = [], []
            for i in idx[b:b + 32]:
                p = Path(rows[i]['image_path']); p = p if p.is_absolute() else ROOT / p
                try:
                    ims.append(Image.open(p).convert('RGB')); ok.append(i)
                except Exception:
                    pass
            if ims:
                x = proc(images=ims, return_tensors='pt').to(dev)
                e = model.get_image_features(**x)
                e = e if torch.is_tensor(e) else e.pooler_output
                P_img[ok] = probs(torch.nn.functional.normalize(e.float(), dim=-1).cpu())
        has = ~np.isnan(P_img[:, 0])
        out = {'n': int(len(rows)), 'n_with_image': len(idx), 'n_image_loaded': int(has.sum())}
        if has.any():
            out['image_only_on_image_posts'] = metrics(y[has], P_img[has])
        for tname, f in (('original', lambda t: t), ('stripped_original_rule', strip_keywords), ('stripped_strict', strict_strip)):
            P_txt = probs(text_emb([f(r['text']) for r in rows]))
            P_mean = P_txt.copy()
            P_mean[has] = 0.5 * P_img[has] + 0.5 * P_txt[has]
            out[tname] = {'text': metrics(y, P_txt), 'mean': metrics(y, P_mean)}
        res['sets'][name] = out
        print(f"{name:30s} n={out['n']:5d} img={out['n_image_loaded']:5d} "
              f"img-only={out.get('image_only_on_image_posts', {}).get('accuracy', float('nan')):.3f} | "
              + ' | '.join(f"{t}: text {out[t]['text']['accuracy']:.3f} mean {out[t]['mean']['accuracy']:.3f}"
                           for t in ('original', 'stripped_original_rule', 'stripped_strict')), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, 'w', encoding='utf-8'), indent=2)
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
