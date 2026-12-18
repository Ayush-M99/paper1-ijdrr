"""
Paper 1 -- late-fusion probe on the leave-one-event-out (LOEO) folds.

Question: the Incidents1M image classifier (v3: 83,838 positive-label images, 5 classes,
class-balanced loss, no CrisisMMD photos) carries no CrisisMMD "photo => hurricane" prior. Does combining its prediction with the
fold model's TEXT prediction recover the unseen earthquake / flood events that
the jointly trained fusion head misses?

No training and no tuning: the combination rules are fixed in advance.
  mean    : p = 0.5 * p_text + 0.5 * p_img   (posts with an image)
  product : p ~ p_text * p_img               (posts with an image)
  posts without an image fall back to p_text.
p_text = the fold's fusion model run in text-only mode (image mask 0).
Image-head classes are matched to the task classes BY NAME; a task class the head lacks gets probability 0
(v3 head has all 5 classes; the v2 4-class head had no tornado).

Inputs : a LOEO fold config (paper1/config/_runs/loeo/<run>.yaml) and the
         Incidents1M full checkpoint (backbone + 4-class head).
Output : JSON with accuracy / macro-F1 for text, image-only, mean, product,
         on original and keyword-stripped text.

Usage (repo root):
  py -3.13 paper1/scripts/p1_late_fusion.py \
      --config paper1/config/_runs/loeo/mexico_earthquake_inc_s42.yaml \
      --img-ckpt models/domain/efficientnet_b0_incidents1m_10ep.full.pt \
      --output models/paper1/loeo/late_fusion/mexico_earthquake_inc_s42.json
"""
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import torch
import timm
import yaml
from PIL import Image
from torchvision import transforms
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from predict_fusion import FusionPredictor          # noqa: E402
from shortcut_tokens import strip_keywords          # noqa: E402

IMG_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_items(cfg, label2id):
    pdir = Path(cfg['PATHS']['PROCESSED_DATA'])
    for cand in ('splits_preprocessed', 'splits'):
        fp = pdir / cand / 'test.json'
        if fp.exists():
            break
    else:
        sys.exit(f'[ERROR] no test.json under {pdir}')
    items = []
    for s in json.load(open(fp, encoding='utf-8')):
        text = (s.get('text') or '').strip()
        lab = s.get('disaster_type')
        if not text or lab not in label2id:
            continue
        items.append({'text': text, 'stripped_text': strip_keywords(text),
                      'image_path': s.get('image_path'), 'label': lab})
    return items


def text_probs(predictor, items, field, classes):
    preds = predictor.predict([{'text': it[field], 'image_path': it.get('image_path')}
                               for it in items], batch_size=32, text_only=True)
    return np.array([[r['all_probabilities'][c] for c in classes] for r in preds])


@torch.no_grad()
def image_probs(items, ckpt_path, classes, device):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    img_classes = ck['classes']
    model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=len(img_classes))
    model.load_state_dict(ck['model_state_dict'])
    model.eval().to(device)
    out = np.full((len(items), len(classes)), np.nan)
    idx = [i for i, it in enumerate(items) if it.get('image_path')]
    for b in range(0, len(idx), 64):
        chunk = idx[b:b + 64]
        ok, xs = [], []
        for i in chunk:
            p = Path(items[i]['image_path'])
            p = p if p.is_absolute() else ROOT / p
            try:
                xs.append(IMG_TF(Image.open(p).convert('RGB')))
                ok.append(i)
            except Exception:
                pass
        if not xs:
            continue
        pr = torch.softmax(model(torch.stack(xs).to(device)), 1).cpu().numpy()
        for row, i in zip(pr, ok):
            full = np.zeros(len(classes))
            for j, c in enumerate(img_classes):
                if c in classes:
                    full[classes.index(c)] = row[j]
            out[i] = full
    return out


def metrics(y, p, classes):
    pred = p.argmax(1)
    present = sorted(set(y) | set(pred.tolist()))
    return {'accuracy': round(float(accuracy_score(y, pred)), 4),
            'f1_macro': round(float(f1_score(y, pred, average='macro', zero_division=0)), 4),
            'pred_counts': {classes[k]: int((pred == k).sum()) for k in range(len(classes))},
            'class_names': [classes[k] for k in present],
            'confusion_matrix': confusion_matrix(y, pred, labels=present).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--img-ckpt', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    predictor = FusionPredictor(config_path=a.config)
    classes = list(predictor.disaster_classes)
    items = load_items(cfg, predictor.label2id)
    y = np.array([classes.index(it['label']) for it in items])
    has_img = np.array([bool(it.get('image_path')) for it in items])
    print(f'{a.config}: {len(items)} test posts, {has_img.sum()} with image')

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    pi = image_probs(items, a.img_ckpt, classes, dev)
    img_ok = ~np.isnan(pi).any(1)

    res = {'config': a.config, 'img_ckpt': a.img_ckpt, 'n': int(len(items)),
           'n_with_image': int(has_img.sum()), 'n_image_loaded': int(img_ok.sum()),
           'rules': 'mean=0.5/0.5, product; no-image posts use text; fixed a priori'}
    if img_ok.any():
        res['image_only_on_image_posts'] = metrics(y[img_ok], pi[img_ok], classes)
    for name, field in (('original', 'text'), ('stripped', 'stripped_text')):
        pt = text_probs(predictor, items, field, classes)
        mean, prod = pt.copy(), pt.copy()
        mean[img_ok] = 0.5 * pt[img_ok] + 0.5 * pi[img_ok]
        pp = pt[img_ok] * pi[img_ok] + 1e-12
        prod[img_ok] = pp / pp.sum(1, keepdims=True)
        res[name] = {'text': metrics(y, pt, classes),
                     'late_mean': metrics(y, mean, classes),
                     'late_product': metrics(y, prod, classes)}
        print(name, {k: v['accuracy'] for k, v in res[name].items()})

    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.output, 'w', encoding='utf-8'), indent=2)
    print('wrote', a.output)


if __name__ == '__main__':
    main()
