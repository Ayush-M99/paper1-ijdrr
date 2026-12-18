# Do Multimodal Crisis Classifiers Generalize to Unseen Disasters?

Code, data splits and result files for the paper

> **Do Multimodal Crisis Classifiers Generalize to Unseen Disasters? Keyword Shortcuts, Modality Shortcuts, and Late Fusion**
> Ayush Mishra, U. Shivani Sri Varshini, G. Pradeep Reddy. Manipal Institute of Technology, MAHE.
> Submitted to the *International Journal of Disaster Risk Reduction*.

The paper tests a text+image classifier of disaster posts (earthquake, flood, wildfire, hurricane,
tornado) in two ways:
- It strips disaster keywords and place names from the text.
- It holds out whole events (leave-one-event-out).

It also compares late fusion with an Incidents1M image classifier and a zero-shot CLIP baseline.

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | Model and evaluation code: fusion model, image classifier, predictor, the three test-set evaluators, CrisisMMD loading and preprocessing |
| `paper1/scripts/` | Everything specific to this paper: data building, leave-one-event-out splits, TAPT, Incidents1M encoder, late fusion, strict keyword stripping, CLIP baseline, checks, tables and figures |
| `paper1/config/` | `config_v3.yaml` (base config), the Incidents1M label map, and `_runs_v3/`, the exact config of every reported run |
| `paper1/paper/` | LaTeX source of the paper (IJDRR, IEEE and ISCRAM versions share one body), figures, PDFs |
| `models/paper1_v3/` | Every evaluation output behind the paper's numbers (JSON) |
| `logs/` | Training logs the paper reads numbers from (TAPT perplexity, image-encoder accuracy) and the automatic check reports |
| `data/splits/` | The exact splits as ID-only manifests (no tweet text, no images); see `data/README.md` |

## Reproducing the paper

All commands run from the repository root. They were run on Windows 11 with Git Bash, Python 3.13 and one NVIDIA RTX 5070 Laptop GPU (8 GB).
Set `PY` if your interpreter is not `python` (e.g. `export PY="py -3.13"`).

```bash
pip install -r requirements.txt   # install the torch/torchvision build for your CUDA version first
# 1. datasets (download the raw data first, see data/README.md)
bash paper1/scripts/run_p1_v3_data.sh
python paper1/scripts/export_split_manifest.py --check data/splits   # compares your splits with ours (see data/README.md)
# 2. all training and evaluation; each step is skipped if its output already exists, so a crash can be resumed
bash paper1/scripts/run_p1_v3.sh          # TAPT, Incidents1M encoder, 13 main runs, 17 leave-one-event-out runs, late fusion
bash paper1/scripts/run_p1_v3_primary.sh  # ablation: Incidents1M encoder without secondary tags
bash paper1/scripts/run_p1_v3_strict.sh   # re-evaluates every model with the strict keyword-stripping rule
python paper1/scripts/p1_clip_zeroshot.py # zero-shot CLIP baseline
# 3. numbers and figures used in the paper
python paper1/scripts/p1_tables.py        # writes paper1/paper/p1_numbers.tex
python paper1/scripts/p1_figures.py       # writes paper1/paper/figs/
```

All training and evaluation took about 20 GPU-hours on the laptop GPU above.
Once step 1 has built the datasets, `p1_tables.py` and `p1_figures.py` rebuild the paper's numbers and figures from the JSON files in `models/paper1_v3/` without retraining. The only exception is the image encoders' validation F1, which is read from the encoder weights.

The paper's result numbers are LaTeX macros in `paper1/paper/p1_numbers.tex`, written by `p1_tables.py`.
To build the paper: `cd paper1/paper && pdflatex paper1_ijdrr && biber paper1_ijdrr && pdflatex paper1_ijdrr && pdflatex paper1_ijdrr`.

## Data

The raw datasets are not redistributed here. Their licences, Twitter's terms and the copyright of the
web images do not allow it. `data/README.md` lists where to get each one and what the
split manifests contain.

## Model weights

Trained weights (fusion models, TAPT text encoders, Incidents1M image encoders) are not in this
repository because of their size. Retrain them with the scripts above. [TO FILL: archive link, e.g. Zenodo DOI, if the weights are deposited.]

## Citation

[TO FILL after acceptance.]

## Licence

The code is released under the MIT License (see `LICENSE`). The licence covers our code, split manifests and result files, not the third-party datasets, which keep their own terms.
