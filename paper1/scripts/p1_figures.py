r"""Paper 1 -- data figures (vector PDF), derived only from result files / generated macros.

Run with the Python that has matplotlib:  py -3.11 paper1/scripts/p1_figures.py
Outputs (paper1/paper/figs/):
  fig_events.pdf      events per class and modality (from p1_numbers.tex \Ev* macros)
  fig_loeo_preds.pdf  distribution of predicted classes on each held-out event, joint fusion,
                      Incidents1M image encoder, seed 42, original text vs strict-stripped text
                      (from models/paper1_v3/loeo and models/paper1_v3/strict/loeo JSONs)
Palette: categorical slots validated with the dataviz validator (light mode); class -> slot fixed.
"""
import json, re, ast
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'paper1' / 'paper' / 'figs'; OUT.mkdir(exist_ok=True)
CLASSES = ['earthquake', 'flood', 'wildfire', 'hurricane', 'tornado']
# fixed class -> colour (validated set #257de0,#f47230,#00b894,#f2a600,#ee7fac)
COL = {'earthquake': '#257de0', 'wildfire': '#f47230', 'flood': '#00b894', 'hurricane': '#f2a600', 'tornado': '#ee7fac'}
TXT, TXT2, GRID = '#1a1a1a', '#555555', '#e4e4e4'
INK, LIGHT = '#2f4b66', '#c5ccd3'   # with-image bars / text-only bars (one hue family, no hatching)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'font.size': 8.5, 'axes.edgecolor': '#888888',
                     'axes.linewidth': 0.6, 'axes.labelcolor': TXT, 'xtick.color': TXT2, 'ytick.color': TXT,
                     'xtick.major.width': 0.6, 'pdf.fonttype': 42})

def macros():
    m = {}
    for line in (ROOT / 'paper1' / 'paper' / 'p1_numbers.tex').read_text(encoding='utf-8').splitlines():
        g = re.match(r'\\newcommand\{\\(\w+)\}\{(.*)\}\s*$', line)
        if g: m[g.group(1)] = g.group(2)
    return m

def num(s): return float(s.replace('{,}', '').split('\\')[0])

# ---------------------------------------------------------------- events x modality
def fig_events(suffix='', size=(3.45, 2.75), fs=8.5, left=0.40):
    """Single-column chart: posts per event, grouped by class; dark = posts with an image, light = text-only."""
    m = macros()
    groups = [('Hurricane', [('Harvey', 'Harvey'), ('Irma', 'Irma'), ('Maria', 'Maria')]),
              ('Earthquake', [('Mexico', 'Mexico'), ('IraqIran', 'Iraq\u2013Iran'), ('Nepal', 'Nepal')]),
              ('Flood', [('SriLanka', 'Sri Lanka'), ('Qld', 'Queensland')]),
              ('Wildfire', [('Wildfire', 'California')]),
              ('Tornado', [('Joplin', 'Joplin')])]
    fig, ax = plt.subplots(figsize=size)
    k = fs / 8.5
    y, ticks, labels, heads = 0.0, [], [], []
    for gi, (cls, evs) in enumerate(groups):
        if gi: y += 0.55
        heads.append((y, cls))
        for key, name in evs:
            n, img = num(m[f'Ev{key}N']), num(m[f'Ev{key}Img'])
            text_only = img == 0
            ax.barh(y, n, height=0.68, color=LIGHT if text_only else INK, linewidth=0)
            ax.text(n + 70, y, f'{int(n):,}', va='center', ha='left', color=TXT2, fontsize=7.5 * k)
            ticks.append(y); labels.append(name); y += 1
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=8 * k)
    ax.set_ylim(y - 0.4, -0.6)
    for yy, cls in heads:   # class names as group headers in the left margin
        ax.annotate(cls, xy=(0, yy), xycoords=('axes fraction', 'data'), xytext=(-54 * k, 0),
                    textcoords='offset points', ha='right', va='center', fontsize=8 * k, fontweight='bold', color=TXT)
    ax.set_xlim(0, 5300); ax.set_xticks([0, 1000, 2000, 3000, 4000, 5000])
    ax.set_xticklabels(['0', '1k', '2k', '3k', '4k', '5k'], fontsize=8.5 * k); ax.set_xlabel('Posts in the corpus', fontsize=8.5 * k)
    ax.xaxis.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True)
    for sp in ['top', 'right', 'left']: ax.spines[sp].set_visible(False)
    ax.tick_params(axis='y', length=0, pad=3); ax.tick_params(axis='x', length=2)
    ax.legend(handles=[Patch(facecolor=INK, label='posts with an image'), Patch(facecolor=LIGHT, label='text-only posts')],
              loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=7.5 * k,
              handlelength=1.2, columnspacing=1.2, borderaxespad=0.1)
    fig.subplots_adjust(left=left, right=0.97, top=0.90, bottom=0.15)
    fig.savefig(OUT / f'fig_events{suffix}.pdf'); plt.close(fig)

# ---------------------------------------------------------------- held-out event predictions
FOLDS = [('hurricane_harvey', 'Harvey', 'hurricane'), ('hurricane_irma', 'Irma', 'hurricane'),
         ('hurricane_maria', 'Maria', 'hurricane'), ('mexico_earthquake', 'Mexico', 'earthquake'),
         ('iraq_iran_earthquake', 'Iraq\u2013Iran', 'earthquake'), ('ACL_ICWSM_Nepal_Earthquake', 'Nepal\u2020', 'earthquake'),
         ('srilanka_floods', 'Sri Lanka', 'flood'), ('ACL_ICWSM_Queensland_Floods', 'Queensland\u2020', 'flood'),
         ('california_wildfires_zs', 'California\u2021', 'wildfire')]

def row(path, cond, true_cls):
    d = json.load(open(path, encoding='utf-8'))
    r = d['results'][cond]
    cm = r['confusion_matrix']; cm = ast.literal_eval(cm) if isinstance(cm, str) else cm
    names = r['class_names']; names = ast.literal_eval(names) if isinstance(names, str) else names
    v = cm[names.index(true_cls)]; tot = sum(v)
    return {c: (100 * v[names.index(c)] / tot if c in names else 0.0) for c in CLASSES}, tot  # absent class = never predicted

def fig_loeo_preds(suffix='', size=(7.0, 3.05), fs=8.0, class_in_label=True, left=0.165):
    """Two confusion-style panels: rows = held-out events, columns = predicted class, cell = % of the
    event's posts; outlined cell = the true class (its value is the accuracy)."""
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('seq', ['#ffffff', '#dbe4ee', '#8fa9c4', '#2f4b66'])
    panels = [('Original text', ROOT / 'models/paper1_v3/loeo', 'fusion_original'),
              ('Keywords stripped (strict rule)', ROOT / 'models/paper1_v3/strict/loeo', 'fusion_stripped')]
    heads = ['Earthquake', 'Flood', 'Wildfire', 'Hurricane', 'Tornado']
    fig, axes = plt.subplots(1, 2, figsize=size)
    k = fs / 8.0
    dump = {}
    for pi, (ax, (title, base, cond)) in enumerate(zip(axes, panels)):
        M = np.zeros((len(FOLDS), len(CLASSES)))
        for i, (fold, name, true_cls) in enumerate(FOLDS):
            dist, tot = row(base / f'{fold}_inc_s42_hard_split.json', cond, true_cls)
            dump[f'{title}|{fold}'] = dist
            M[i] = [dist[c] for c in CLASSES]
        ax.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect='auto')
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                ax.text(j, i, f'{v:.0f}' if v >= 0.5 else '\u00b7', ha='center', va='center', fontsize=7.5 * k,
                        color='white' if v >= 60 else (TXT if v >= 0.5 else '#aaaaaa'))
            jt = CLASSES.index(FOLDS[i][2])
            ax.add_patch(plt.Rectangle((jt - 0.5, i - 0.5), 1, 1, fill=False, edgecolor='#000000', linewidth=1.5, zorder=6))
        ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(heads if class_in_label else ['Earthq.', 'Flood', 'Wildfire', 'Hurric.', 'Tornado'], fontsize=7.8 * k)
        ax.xaxis.tick_top(); ax.tick_params(length=0, pad=2)
        ax.set_xticks(np.arange(-0.5, len(CLASSES), 1), minor=True); ax.set_yticks(np.arange(-0.5, len(FOLDS), 1), minor=True)
        ax.grid(which='minor', color='#ffffff', linewidth=1.2, zorder=3); ax.tick_params(which='minor', length=0)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.set_title(title, fontsize=9 * k, color=TXT, pad=16 * k, fontweight='bold')
        ax.set_yticks(range(len(FOLDS)))
        ax.set_yticklabels(([f'{n} ({c})' for _, n, c in FOLDS] if class_in_label else [n for _, n, c in FOLDS]) if pi == 0 else [], fontsize=8 * k)
    fig.text(0.5, 0.015, 'Predicted class (% of the held-out event\u2019s posts; outlined cell = true class, i.e. accuracy)',
             ha='center', fontsize=7.8 * k, color=TXT2)
    fig.subplots_adjust(left=left, right=0.995, top=0.86, bottom=0.08, wspace=0.06)
    fig.savefig(OUT / f'fig_loeo_preds{suffix}.pdf'); plt.close(fig)
    if not suffix: json.dump(dump, open(OUT / 'fig_loeo_preds_data.json', 'w'), indent=1)

if __name__ == '__main__':
    fig_events(); fig_loeo_preds()
    # single-column journal layout (IJDRR/ISCRAM, text width 5.4 in): drawn at final size, larger type
    fig_events('_1col', size=(5.0, 3.55), fs=10.0, left=0.33)
    fig_loeo_preds('_1col', size=(5.4, 3.9), fs=8.6, class_in_label=False, left=0.135)
    print('ok', sorted(p.name for p in OUT.iterdir()))
