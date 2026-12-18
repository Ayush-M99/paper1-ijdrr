r"""Paper 1 -- run an existing evaluation script with the STRICT stripping rule.

Usage:  py -3.13 paper1/scripts/p1_strict_run.py <script.py> [that script's args...]

Loads <script.py> as a module, replaces its module-level `strip_keywords` (and the
token lists, if present) with paper1/scripts/p1_strict_strip.py, then calls its
main(). Works for scripts/evaluate_hard_split.py, paper1/scripts/p1_heldout_dedup_eval.py
and paper1/scripts/p1_late_fusion.py, which all import `strip_keywords` by name.
No shared file is modified; P2's scripts/shortcut_tokens.py stays as it is.
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(HERE))
import p1_strict_strip as pss   # noqa: E402

target = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(target.parent))
spec = importlib.util.spec_from_file_location(target.stem + '_strict', target)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
if not hasattr(mod, 'strip_keywords'):
    sys.exit(f'{target.name} has no module-level strip_keywords; refusing to run')
mod.strip_keywords = pss.strict_strip
for name in ('DISASTER_TOKENS', 'EVENT_TOKENS', 'ALL_TOKENS'):
    if hasattr(mod, name):
        setattr(mod, name, getattr(pss, name))
print(f'[strict] {target.name}: strip_keywords -> p1_strict_strip.strict_strip', flush=True)
sys.argv = [str(target)] + sys.argv[2:]
mod.main()
