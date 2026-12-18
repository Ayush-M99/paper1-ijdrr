# Data

This folder is empty in the repository except for `splits/`. Download the raw datasets below,
place them at the paths shown, then run `bash paper1/scripts/run_p1_v3_data.sh` from the repository root.

| Dataset | Used for | Place at | Source |
|---|---|---|---|
| CrisisMMD v2.0 (tweets + images, 7 events of 2017) | Hurricanes Harvey, Irma and Maria; Mexico and Iraq–Iran earthquakes; Sri Lanka floods; California wildfires | `data/raw/CrisisMMD/CrisisMMD_v2.0/CrisisMMD_v2.0/` (contains `annotations/`, `data_image/`) | CrisisNLP (crisisnlp.qcri.org); Alam, Ofli and Imran, ICWSM 2018 |
| ACL/ICWSM 2018 datasets (text only) | 2015 Nepal earthquake, 2013 Queensland floods | `ACL_ICWSM_2018_datasets/ACL_ICWSM_2018_datasets/{nepal,queensland}/` | CrisisNLP; Alam, Joty and Imran, ACL 2018 / ICWSM 2018 |
| ISCRAM 2013 Joplin tornado (text only) | 2011 Joplin tornado | `ACL_ICWSM_2018_datasets/ISCRAM2013/ISCRAM2013_dataset/Joplin_2011_labeled_data/` | CrisisNLP; Imran et al., ISCRAM 2013 |
| Incidents1M annotations | Image encoder (5 classes) | `data/incidents1m/raw/eccv_train.json`, `eccv_val.json` | Incidents dataset, Weber et al., ECCV 2020 (github.com/ethanweber/IncidentsDataset) |

`run_p1_v3_data.sh` downloads the Incidents1M images from the URLs in the annotation files.
Many of those URLs are no longer reachable, so a new download will not contain every image we used.
`splits/incidents1m_5class.csv.gz` lists the exact images (URL, class, file name).

## Split manifests (`splits/`)

The manifests hold IDs and labels only, no tweet text and no images. One row per post or image:

| File | Rows | Columns |
|---|---|---|
| `corpus_v3.csv.gz` | 31,551 | `set` (train / val / test / heldout_nepal_test / heldout_queensland_test / heldout_joplin_tornado_test), `source`, `event`, `class`, `key` |
| `loeo_v3.csv.gz` | 249,458 | `fold` (held-out event; `california_wildfires_zs` is the zero-shot wildfire fold), `set`, `source`, `event`, `class`, `key` |
| `incidents1m_5class.csv.gz` | 83,838 | `class`, `tag_source` (primary or secondary tag), `file`, `url` |

How `key` identifies a post:
- **CrisisMMD:** `<tweet id>|<image file name>`, since one tweet can carry several images.
- **ACL/ICWSM:** the tweet id.
- **ISCRAM 2013:** that dataset has no tweet ids, so `sha1:` plus the first 16 hex digits of the SHA-1 of the tweet text.

After building the data, compare your splits with ours:

```bash
python paper1/scripts/export_split_manifest.py --check data/splits
```

**The manifests, not the build scripts, define the exact data.** Our CrisisMMD files were
built in March 2026 with an earlier version of `scripts/load_crisismmd.py`, which is not in
this repository. The current version produces the same 18,082 CrisisMMD posts with the same
text and labels. For 2,047 posts of tweets with several images, it attaches the post's own
image file; the earlier version attached another image of the same tweet (once, no image).
Because the split step ran on the earlier files, a rebuild may assign posts to train/val/test
differently. The Incidents1M download also loses images whose URLs have died.
To reproduce our numbers exactly, use the posts, image files and sets listed in `splits/`.
