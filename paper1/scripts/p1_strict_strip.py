r"""Paper 1 -- STRICT keyword stripping (secondary diagnostic).

Why this exists
---------------
The original hard-split list (scripts/shortcut_tokens.py, shared with P2 and left
unchanged) has two gaps found on 13 Dec 2026 while checking v3 run 1:
  1. It has no place names for the two ACL events added in v2 (Nepal earthquake,
     Queensland floods).
  2. It matches whole words only (regex \b), so compound hashtags such as
     #nepalquake, #qldfloods or #hurricaneharvey keep the class/event cue.
On the v3 test set 39.5% of posts still contained a class stem or event name after
the original stripping (flood 81.8%, earthquake 63.7%).

Rule (fixed before any model was evaluated with it)
---------------------------------------------------
Text is split on whitespace. A token is removed if, after lower-casing and dropping
leading '#'/'@' and surrounding punctuation:
  (a) it CONTAINS any disaster stem in DISASTER_STEMS (so "#nepalquake",
      "firefighters", "storms", "hurricaneharvey" are all removed), or
  (b) it contains a place/event name of length >= 6 from EVENT_NAMES, or
  (c) it STARTS or ENDS with a shorter (< 6 chars) event name (so "irma2017" and
      "#hurricaneirma" go, but "confirmation" stays), except the very short
      names in WHOLE_WORD_ONLY, which must match the whole token.
Multi-word names ("puerto rico", "sri lanka", ...) are removed first as phrases.
EVENT_NAMES = for each of the 10 corpus events: event name, country, and the main
affected region / city names. The original list is a strict subset of this rule.

This is a P1-only file. Do not import it from P2 code.
"""
import re

DISASTER_STEMS = [
    'quake', 'seism', 'tremor', 'aftershock',
    'flood', 'inundat',
    'fire',                      # wildfire, bushfire, fire, firefighters
    'hurrican', 'cyclon', 'typhoon', 'storm',
    'tornad', 'twister', 'funnel', 'supercell',
]

EVENT_NAMES = {
    'hurricane_harvey':     ['harvey', 'houston', 'texas', 'rockport', 'beaumont', 'galveston'],
    'hurricane_irma':       ['irma', 'florida', 'miami', 'tampa', 'keys', 'barbuda', 'cuba', 'caribbean'],
    'hurricane_maria':      ['maria', 'puerto rico', 'puertorico', 'dominica', 'san juan', 'sanjuan'],
    'mexico_earthquake':    ['mexico', 'mexico city', 'oaxaca', 'puebla', 'morelos', 'chiapas'],
    'iraq_iran_earthquake': ['iraq', 'iran', 'kermanshah', 'kurdistan', 'sarpol'],
    'california_wildfires': ['california', 'napa', 'sonoma', 'santa rosa', 'ventura', 'mendocino'],
    'srilanka_floods':      ['srilanka', 'sri lanka', 'lanka', 'colombo', 'ceylon'],
    'nepal_earthquake':     ['nepal', 'kathmandu', 'everest', 'gorkha', 'himalaya'],
    'queensland_floods':    ['queensland', 'qld', 'brisbane', 'bundaberg', 'rockhampton', 'australia'],
    'joplin_tornado':       ['joplin', 'missouri'],
}
WHOLE_WORD_ONLY = {'keys', 'qld', 'cuba', 'iran', 'iraq', 'napa'}

_ALL_NAMES = sorted({n for v in EVENT_NAMES.values() for n in v}, key=lambda s: -len(s))
_PHRASES = [n for n in _ALL_NAMES if ' ' in n]
_SINGLE = [n for n in _ALL_NAMES if ' ' not in n]
_LONG = [n for n in _SINGLE if len(n) >= 6]
_SHORT = [n for n in _SINGLE if len(n) < 6 and n not in WHOLE_WORD_ONLY]
_PHRASE_RE = re.compile(r'(?<![a-z])(?:' + '|'.join(re.escape(p) for p in _PHRASES) + r')(?![a-z])',
                        flags=re.IGNORECASE)
_EDGE = re.compile(r'^[^a-z0-9]+|[^a-z0-9]+$')

# Exposed for the JSON 'config' block written by evaluate_hard_split.py
DISASTER_TOKENS = [f'*{s}*' for s in DISASTER_STEMS]
EVENT_TOKENS = _ALL_NAMES
ALL_TOKENS = DISASTER_TOKENS + EVENT_TOKENS


def _drop(tok: str) -> bool:
    t = _EDGE.sub('', tok.lower().lstrip('#@'))
    if not t:
        return False
    if any(s in t for s in DISASTER_STEMS):
        return True
    if any(n in t for n in _LONG):
        return True
    if t in WHOLE_WORD_ONLY:
        return True
    return any(t.startswith(n) or t.endswith(n) for n in _SHORT)


def strict_strip(text: str) -> str:
    if not text:
        return text
    text = _PHRASE_RE.sub(' ', text)
    return ' '.join(w for w in text.split() if not _drop(w))
