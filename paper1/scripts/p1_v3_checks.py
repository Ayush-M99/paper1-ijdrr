"""
Paper 1 v3 -- binary verification gates. Each check prints PASS/FAIL; exit code 1 if any FAIL.
Encodes every past mistake as a check so it cannot recur silently.

  --stage data     before training   (corpus + image set + configs)
  --stage results  after the run     (every expected output exists, sane, no FATAL)

Run (repo root): py -3.13 paper1/scripts/p1_v3_checks.py --stage data
"""
import argparse
import glob
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, str(Path(__file__).parent))
from build_loeo_splits import norm, event_of  # noqa: E402

DATA = Path('data/processed_v3/splits_preprocessed')
IMG = Path('data/incidents1m/5class_clean')
OUT = Path('models/paper1_v3')
CLASSES = ['earthquake', 'flood', 'hurricane', 'tornado', 'wildfire']
fails = []


def check(name, ok, detail=''):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f'  [{detail}]' if detail else ''))
    if not ok:
        fails.append(name)


def stage_data():
    S = {s: json.load(open(DATA / f'{s}.json', encoding='utf-8')) for s in ('train', 'val', 'test')}
    allp = [x for d in S.values() for x in d]

    # M1: ACL tweets loaded twice (v2 bug)
    for src in ('ACL_ICWSM_Nepal_Earthquake', 'ACL_ICWSM_Queensland_Floods'):
        ids = [x['tweet_id'] for x in allp if x.get('source') == src]
        check(f'no duplicate tweet_id in {src}', len(ids) == len(set(ids)), f'{len(ids)} rows, {len(set(ids))} ids')
    # M2: test text also in training (leakage through duplicates / retweets / multi-image tweets)
    tr = {norm(x['text']) for x in S['train'] + S['val']}
    leak = sum(norm(x['text']) in tr for x in S['test'])
    check('no test text appears in train/val', leak == 0, f'{leak} overlaps')
    # M2b: near-duplicates (nested retweets, re-shared headlines) -- TF-IDF cosine >= 0.8
    from p1_textdup import max_sim, NEAR_DUP
    ms = max_sim([norm(x['text']) for x in S['test']], sorted(tr))
    check(f'no test text near-duplicate (cos>={NEAR_DUP}) of train/val', int((ms >= NEAR_DUP).sum()) == 0,
          f'{int((ms >= NEAR_DUP).sum())} near-dups, max {ms.max():.3f}')
    ids_tr = {str(x.get('id') or x.get('tweet_id')) for x in S['train'] + S['val'] if x.get('id') or x.get('tweet_id')}
    idov = sum(str(x.get('id') or x.get('tweet_id')) in ids_tr for x in S['test'] if x.get('id') or x.get('tweet_id'))
    check('no test tweet id in train/val', idov == 0, str(idov))
    # M2c: same photo re-shared by different tweets (identical bytes or dHash <= 4)
    from p1_textdup import image_hashes, image_near_dup_of, img_file, IMG_NEAR_DUP
    ht, he = image_hashes(S['train'] + S['val']), image_hashes(S['test'])
    nd = int(image_near_dup_of(he, ht).sum())
    check(f'no test image near-identical (dHash<={IMG_NEAR_DUP}) to a train/val image', nd == 0, str(nd))
    def _md5s(R):
        out = set()
        for x in R:
            f = img_file(x.get('image_path')) if x.get('image_path') else None
            if f:
                out.add(hashlib.md5(open(f, 'rb').read()).hexdigest())
        return out
    mo = len(_md5s(S['train'] + S['val']) & _md5s(S['test']))
    check('no test image byte-identical to a train/val image', mo == 0, str(mo))
    # M2d: encoder pre-training images (Incidents1M) must not contain any CrisisMMD photo
    import numpy as _np
    from p1_textdup import _DEGENERATE
    cf = IMG / '_dhash.json'
    if cf.exists():
        cache = json.load(open(cf))
        files = [str(p).replace('\\', '/') for p in (IMG / 'images').rglob('*') if p.is_file()]
        miss = sum(f not in cache for f in files)
        C = _np.array(sorted({h for h in ht + he if h is not None}), dtype=_np.uint64)
        cm = _md5s(allp)
        bad = 0
        for f in files:
            m, h = cache.get(f, [None, None])
            if m in cm or (h is not None and h not in _DEGENERATE and
                           int(_np.bitwise_count(_np.bitwise_xor(C, _np.uint64(h))).min()) <= IMG_NEAR_DUP):
                bad += 1
        check('Incidents1M has no photo of any CrisisMMD image (md5 / dHash)', bad == 0 and miss == 0,
              f'{bad} overlapping, {miss} unhashed (run remove_incidents1m_crisismmd_overlap.py)')
    else:
        check('Incidents1M vs CrisisMMD overlap checked', False, 'run remove_incidents1m_crisismmd_overlap.py')
    # expected sources and sizes
    ev = Counter(event_of(x) for x in allp)
    check('all 7 CrisisMMD events present', all(e in ev for e in (
        'california_wildfires', 'hurricane_harvey', 'hurricane_irma', 'hurricane_maria',
        'iraq_iran_earthquake', 'mexico_earthquake', 'srilanka_floods')))
    check('CrisisMMD = 18,082 image records', sum(v for k, v in ev.items() if not k.startswith(('ACL', 'ISCRAM'))) == 18082)
    check('Nepal = 3,867 (train+dev relevant, unique IDs)', ev.get('ACL_ICWSM_Nepal_Earthquake') == 3867, str(ev.get('ACL_ICWSM_Nepal_Earthquake')))
    check('Queensland = 3,787 (train+dev relevant, unique IDs)', ev.get('ACL_ICWSM_Queensland_Floods') == 3787, str(ev.get('ACL_ICWSM_Queensland_Floods')))
    check('5 classes in every split', all(set(x['disaster_type'] for x in d) == set(CLASSES) for d in S.values()))
    # cross-event test sets must not be in training text
    for f in glob.glob('data/processed_v3/cross_event_test/*.json'):
        d = json.load(open(f, encoding='utf-8'))
        o = sum(norm(x['text']) in tr for x in d)
        check(f'held-out {Path(f).stem}: overlap with train/val reported', True, f'{o}/{len(d)} texts also in train (report in paper)')

    # M3: Incidents1M negatives used as positives (v2 bug)
    ents = {}
    for jf in ('eccv_train.json', 'eccv_val.json'):
        for k, v in json.load(open(f'data/incidents1m/raw/{jf}', encoding='utf-8')).items():
            u = (v.get('url') or '').strip()
            if u:
                ents.setdefault(hashlib.sha256(u.encode()).hexdigest()[:8], []).append(v['incidents'])
    lm = yaml.safe_load(open('paper1/config/incidents1m_label_map.yaml'))
    tags = {c: set(t) for c, t in lm.items()}
    tags['tornado'] = {'tornado'}
    tags['earthquake'] |= {'collapsed', 'damaged'}
    tags['wildfire'] |= {'burned'}
    for c in CLASSES:
        files = list((IMG / 'images' / c).glob('*.jpg'))
        bad = sum(1 for p in files
                  if not any(e.get(t) == 1 for e in ents.get(p.stem, []) for t in tags[c])
                  or any(e.get(t) == 0 for e in ents.get(p.stem, []) for t in tags[c]))
        check(f'Incidents1M {c}: every image is a POSITIVE for its class', bad == 0 and files, f'{len(files)} files, {bad} not positive')
    st = json.load(open(IMG / 'stats.json')) if (IMG / 'stats.json').exists() else {}
    check('clean image build finished (stats.json)', bool(st), str(st.get('per_class')))

    # M4: configs pointing at stale data / noisy encoder
    for f in glob.glob('paper1/config/_runs_v3/**/*.yaml', recursive=True):
        c = yaml.safe_load(open(f))
        ic = c['FUSION_MODEL'].get('IMAGE_ENCODER_CKPT')
        pd = c['PATHS']['PROCESSED_DATA']
        ok = ('v2' not in str(pd)) and (ic in (None, 'models/domain/efficientnet_b0_incidents1m_clean5.pt'))
        if not ok:
            check(f'config {f} uses v3 data + clean encoder', False, f'{pd} {ic}')
    check('base config is v3', yaml.safe_load(open('paper1/config/config_v3.yaml'))['PATHS']['PROCESSED_DATA'] == 'data/processed_v3')


def stage_results():
    runs = [f'{t}_{i}_s{s}' for t, i in (('tapt', 'inc'), ('base', 'inc'), ('tapt', 'in1k'), ('base', 'in1k'))
            for s in (42, 123, 456)] + ['leak_inc_s42']
    for r in runs:
        for suf in ('hard_split', 'joplin', 'acl_icwsm', 'heldout_dedup'):
            check(f'{r} {suf}', (OUT / f'{r}_{suf}.json').exists())
        if '_inc_' in r:
            check(f'{r} late fusion', (OUT / 'late_fusion' / f'{r}.json').exists())
        log = Path(f'logs/p1v3_{r}.log')
        txt = log.read_text(encoding='utf-8', errors='replace') if log.exists() else None
        n = txt.count('FATAL') if txt is not None else -1
        check(f'{r} log has no FATAL', n == 0, str(n))
        # no train-time '[mitigation]' text option may be active in any P1 run
        check(f'{r} no [mitigation] option active', txt is not None and '[mitigation]' not in txt)
        # train_fusion_model silently falls back to base DistilBERT / ImageNet if a checkpoint path is missing,
        # so the log must show exactly the intended encoders
        if txt is not None:
            t_, i_ = r.split('_')[0], r.split('_')[1]
            want_t = {'tapt': 'Text encoder loaded from TAPT ckpt: models/domain/distilbert_tapt_v3_trainonly',
                      'leak': 'Text encoder loaded from TAPT ckpt: models/domain/distilbert_tapt_v3_leak'}.get(t_)
            norm_txt = txt.replace('\\', '/')
            if want_t:
                check(f'{r} text encoder = {t_}', want_t in norm_txt)
            else:
                check(f'{r} text encoder = base', 'Text encoder loaded from TAPT ckpt' not in norm_txt)
            inc_line = 'Image encoder loaded from ckpt: models/domain/efficientnet_b0_incidents1m_clean5.pt'
            check(f'{r} image encoder = {i_}', (inc_line in norm_txt) if i_ == 'inc' else ('Image encoder loaded from ckpt' not in norm_txt))
    # leakage audit must exist and show no train->test leak on the main split
    la = OUT / 'leakage_audit.json'
    if la.exists():
        A = json.load(open(la, encoding='utf-8'))
        m = A.get('main_test_vs_trainval', {})
        check('leakage: main test tweet-id overlap 0', m.get('T1_id_overlap') == 0, str(m.get('T1_id_overlap')))
        check('leakage: main test exact-text overlap 0', m.get('T2_exact_text') == 0, str(m.get('T2_exact_text')))
        mi = A.get('main_images', {})
        check('leakage: main test identical images 0', mi.get('I1_md5_overlap') == 0, str(mi.get('I1_md5_overlap')))
    else:
        check('leakage audit present', False, 'run paper1/scripts/p1_leakage_audit.py')
    ev = ['hurricane_harvey', 'hurricane_irma', 'hurricane_maria', 'mexico_earthquake', 'iraq_iran_earthquake',
          'ACL_ICWSM_Nepal_Earthquake', 'srilanka_floods', 'ACL_ICWSM_Queensland_Floods']
    for e in ev:
        for i in ('inc', 'in1k'):
            check(f'loeo {e}_{i}', (OUT / 'loeo' / f'{e}_{i}_s42_hard_split.json').exists())
            check(f'loeo late {e}_{i}', (OUT / 'loeo' / 'late_fusion' / f'{e}_{i}_s42.json').exists())
    check('zero-shot wildfire', (OUT / 'loeo' / 'late_fusion' / 'california_wildfires_zs_inc_s42.json').exists())
    for e in ev + ['california_wildfires_zs']:
        for i in (('inc',) if e == 'california_wildfires_zs' else ('inc', 'in1k')):
            lg = Path(f'logs/p1v3_loeo_{e}_{i}_s42.log')
            if not lg.exists():
                check(f'loeo log {e}_{i}', False, 'missing'); continue
            t = lg.read_text(encoding='utf-8', errors='replace').replace('\\', '/')
            check(f'loeo {e}_{i} text encoder = base', 'Text encoder loaded from TAPT ckpt' not in t)
            il = 'Image encoder loaded from ckpt: models/domain/efficientnet_b0_incidents1m_clean5.pt'
            check(f'loeo {e}_{i} image encoder = {i}', (il in t) if i == 'inc' else ('Image encoder loaded from ckpt' not in t))
    # every late-fusion output must come from the clean 5-class Incidents1M head (never a superseded encoder)
    for lf in sorted(list((OUT / 'late_fusion').glob('*.json')) + list((OUT / 'loeo' / 'late_fusion').glob('*.json'))):
        d = json.load(open(lf, encoding='utf-8'))
        check(f'late fusion {lf.name} uses clean5 head', 'incidents1m_clean5' in str(d.get('img_ckpt', '')), str(d.get('img_ckpt')))
    # every LOEO fold: held-out test shares no text (exact / cos>=0.8) and no photo with its train/val
    from p1_textdup import max_sim, NEAR_DUP, image_hashes, image_near_dup_of
    for e in ev + ['california_wildfires_zs']:
        sp = Path('data/loeo_v3') / e / 'splits_preprocessed'
        if not sp.exists():
            check(f'loeo split {e} exists', False); continue
        trv = json.load(open(sp / 'train.json', encoding='utf-8')) + json.load(open(sp / 'val.json', encoding='utf-8'))
        tst = json.load(open(sp / 'test.json', encoding='utf-8'))
        ms = max_sim([norm(x['text']) for x in tst], sorted({norm(x['text']) for x in trv}))
        nimg = int(image_near_dup_of(image_hashes(tst), image_hashes(trv)).sum())
        check(f'loeo {e}: no text/photo leak', int((ms >= NEAR_DUP).sum()) == 0 and nimg == 0,
              f'text near-dups {int((ms >= NEAR_DUP).sum())}, photo dups {nimg}')
    # sanity: text-only original accuracy should be high on the in-distribution test
    for r in runs:
        f = OUT / f'{r}_hard_split.json'
        if f.exists():
            d = json.load(open(f))
            a = d.get('results', d).get('text_only_original', {}).get('accuracy') if isinstance(d, dict) else None
            if a is not None:
                check(f'{r} text-only original acc plausible (0.80-1.0)', 0.80 <= a <= 1.0, f'{a}')


def stage_strict():
    """Strict-stripping re-evaluation (run_p1_v3_strict.sh -> models/paper1_v3/strict/)."""
    ST = OUT / 'strict'
    runs = [f'{t}_{i}_s{s}' for t, i in (('tapt', 'inc'), ('base', 'inc'), ('tapt', 'in1k'), ('base', 'in1k'))
            for s in (42, 123, 456)] + ['leak_inc_s42']
    ev = ['hurricane_harvey', 'hurricane_irma', 'hurricane_maria', 'mexico_earthquake', 'iraq_iran_earthquake',
          'ACL_ICWSM_Nepal_Earthquake', 'srilanka_floods', 'ACL_ICWSM_Queensland_Floods']
    loeo = [f'{e}_{i}_s42' for e in ev for i in ('inc', 'in1k')] + ['california_wildfires_zs_inc_s42']

    def same_orig(a_path, b_path, label):
        # keyword-present configs do not depend on the stripping rule: identical model -> same accuracy
        if not (a_path.exists() and b_path.exists()):
            check(f'{label} strict file exists', b_path.exists()); return
        a, b = json.load(open(a_path, encoding='utf-8')), json.load(open(b_path, encoding='utf-8'))
        for cfg in ('text_only_original', 'fusion_original'):
            x, y = a['results'][cfg]['accuracy'], b['results'][cfg]['accuracy']
            check(f'{label} {cfg} unchanged by strict rule', abs(x - y) <= 0.002, f'{x:.4f} vs {y:.4f}')
        toks = b.get('config', {}).get('disaster_tokens_stripped', [])
        check(f'{label} used strict token list', '*quake*' in toks, str(toks[:2]))

    for r in runs:
        same_orig(OUT / f'{r}_hard_split.json', ST / f'{r}_hard_split.json', r)
        check(f'{r} strict heldout', (ST / f'{r}_heldout_dedup.json').exists())
        if '_inc_' in r:
            check(f'{r} strict late fusion', (ST / 'late_fusion' / f'{r}.json').exists())
    for r in loeo:
        same_orig(OUT / 'loeo' / f'{r}_hard_split.json', ST / 'loeo' / f'{r}_hard_split.json', f'loeo {r}')
        check(f'loeo {r} strict late fusion', (ST / 'loeo' / 'late_fusion' / f'{r}.json').exists())
    # late fusion: original-text results must match the non-strict run of the same model
    for lf in sorted(list((ST / 'late_fusion').glob('*.json')) + list((ST / 'loeo' / 'late_fusion').glob('*.json'))):
        rel = lf.relative_to(ST)
        b = json.load(open(lf, encoding='utf-8'))
        check(f'strict {rel} uses clean5 head', 'incidents1m_clean5' in str(b.get('img_ckpt', '')))
        a_path = OUT / rel
        if a_path.exists():
            a = json.load(open(a_path, encoding='utf-8'))
            x, y = a['original']['late_mean']['accuracy'], b['original']['late_mean']['accuracy']
            check(f'strict {rel} original late_mean unchanged', abs(x - y) <= 0.002, f'{x:.4f} vs {y:.4f}')
    lg = Path('logs/p1v3_strict.log')
    t = lg.read_text(encoding='utf-8', errors='replace') if lg.exists() else ''
    check('strict log present', lg.exists())
    check('strict log has no FATAL', t.count('FATAL') == 0, str(t.count('FATAL')))
    check('strict log has no Traceback', t.count('Traceback') == 0, str(t.count('Traceback')))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['data', 'results', 'strict'], required=True)
    a = ap.parse_args()
    {'data': stage_data, 'results': stage_results, 'strict': stage_strict}[a.stage]()
    print(f'\n{len(fails)} FAIL' if fails else '\nALL PASS')
    sys.exit(1 if fails else 0)
