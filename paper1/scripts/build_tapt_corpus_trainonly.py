"""TAPT corpus from TRAIN + VAL tweets only (no test split, no held-out event slices).

The original corpus (build_text_ssl_corpus.py) also contained test-split and held-out tweet
text, which makes TAPT transductive. This builder removes that leakage for Paper 1.
Usage: python paper1/scripts/build_tapt_corpus_trainonly.py
"""
import json
import os
from pathlib import Path

_D = os.environ.get('P1_DATA', 'data/processed_v2')
SPLITS = Path(_D) / 'splits_preprocessed'
HELD_OUT = Path(_D) / 'cross_event_test'
OUT = Path(os.environ.get('P1_TAPT_CORPUS', 'data/text_ssl/crisis_corpus_trainonly.txt'))

def norm(s):
    return ' '.join(str(s).split()).strip().lower()

forbid = set()
for f in [SPLITS / 'test.json', *HELD_OUT.glob('*.json')]:
    for s in json.load(open(f, encoding='utf-8')):
        forbid.add(norm(s.get('text', '')))

seen, lines, dropped = set(), [], 0
for name in ('train.json', 'val.json'):
    for s in json.load(open(SPLITS / name, encoding='utf-8')):
        t = ' '.join(str(s.get('text', '')).split())
        k = t.lower()
        if not t or k in seen:
            continue
        if k in forbid:          # identical text also present in test / held-out (retweets, duplicates)
            dropped += 1
            continue
        seen.add(k); lines.append(t)
# near-duplicates of test / held-out posts (cos >= 0.8, paper1/scripts/p1_textdup.py) are dropped too
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_textdup import norm as dnorm, max_sim, NEAR_DUP
_held = sorted({dnorm(s.get('text', '')) for f in [SPLITS / 'test.json', *HELD_OUT.glob('*.json')]
                for s in json.load(open(f, encoding='utf-8'))})
_ms = max_sim([dnorm(t) for t in lines], _held)
near = int((_ms >= NEAR_DUP - 0.03).sum())
lines = [t for t, m in zip(lines, _ms) if m < NEAR_DUP - 0.03]
dropped += near
OUT.write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(f'wrote {OUT}: {len(lines)} tweets (train+val, deduped); dropped {dropped} also present in test/held-out')
