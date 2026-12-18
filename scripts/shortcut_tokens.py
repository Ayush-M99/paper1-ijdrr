"""
Keyword list for the ORIGINAL stripping rule (disaster-type words and event/place names).

Used by scripts/evaluate_hard_split.py and the Paper 1 evaluation scripts. The stricter
rule used for the paper's headline numbers is paper1/scripts/p1_strict_strip.py.
"""

import re

# Disaster-type tokens (directly class-revealing words)
DISASTER_TOKENS = [
    "earthquake", "earthquakes", "quake", "quakes", "tremor", "tremors",
    "seismic", "aftershock", "aftershocks",
    "flood", "flooding", "flooded", "floods", "inundation", "floodwater",
    "floodwaters",
    "wildfire", "wildfires", "bushfire", "bushfires",
    "forest fire", "forest fires", "brush fire", "brush fires",
    "hurricane", "hurricanes", "cyclone", "cyclones",
    "typhoon", "typhoons", "tropical storm", "tropical storms",
    "tornado", "tornadoes", "twister", "twisters", "funnel cloud", "funnel clouds",
    "supercell", "supercells",
]

# Event / location tokens (deterministic event predictors in CrisisMMD)
EVENT_TOKENS = [
    # Hurricane Harvey / Irma / Maria
    "harvey", "irma", "maria",
    "houston", "florida", "puerto rico", "texas",
    "miami", "tampa", "keys",
    # Mexico / Iraq-Iran earthquakes
    "mexico", "mexico city", "oaxaca", "puebla",
    "iraq", "iran", "kermanshah",
    # California wildfires
    "california", "napa", "sonoma", "santa rosa", "ventura",
    # Sri Lanka floods
    "srilanka", "sri lanka", "colombo", "ceylon",
    # ISCRAM 2013 Joplin tornado (NEW in v2)
    "joplin", "missouri", "mo tornado", "joplin mo",
]

# Sort longer phrases first so "sri lanka" is removed before "lanka"
ALL_TOKENS = sorted(
    set(DISASTER_TOKENS) | set(EVENT_TOKENS),
    key=lambda s: -len(s),
)

_STRIP_PATTERN = re.compile(
    r'\b(?:' + '|'.join(re.escape(t) for t in ALL_TOKENS) + r')\b',
    flags=re.IGNORECASE,
)
_WS_PATTERN = re.compile(r'\s+')


def strip_keywords(text: str) -> str:
    """Remove disaster-type and event/location tokens from the text."""
    if not text:
        return text
    stripped = _STRIP_PATTERN.sub(' ', text)
    stripped = _WS_PATTERN.sub(' ', stripped).strip()
    return stripped

