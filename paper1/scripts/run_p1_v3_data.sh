#!/usr/bin/env bash
# Paper 1 -- build every dataset the experiments read, from the raw downloads.
# Run from the repo root, BEFORE paper1/scripts/run_p1_v3.sh.  See data/README.md for downloads.
#
#   inputs : data/raw/CrisisMMD/CrisisMMD_v2.0/CrisisMMD_v2.0/   (CrisisMMD v2.0, with images)
#            ACL_ICWSM_2018_datasets/                             (ACL/ICWSM 2018 + ISCRAM 2013 Joplin)
#            data/incidents1m/raw/eccv_{train,val}.json           (Incidents1M annotation files)
#   outputs: data/processed/            CrisisMMD in the unified JSON format
#            data/processed_balanced/   CrisisMMD + ACL/ICWSM (intermediate; v3 keeps its CrisisMMD part only)
#            data/processed_v3/         5-class corpus used by every experiment (group-aware split)
#            data/incidents1m/5class_clean/   Incidents1M positives-only image set (downloaded)
#
# Optional check after it finishes: compare your split with the released one
#   python paper1/scripts/export_split_manifest.py --check data/splits
set -euo pipefail
PY="${PY:-python}"

echo "== [d1] CrisisMMD -> unified JSON $(date +%H:%M)"
$PY scripts/load_crisismmd.py
echo "== [d2] text preprocessing $(date +%H:%M)"
$PY scripts/preprocess_data.py
echo "== [d3] add ACL/ICWSM (intermediate) $(date +%H:%M)"
$PY scripts/integrate_acl_icwsm.py --output-dir data/processed_balanced
echo "== [d4] 5-class corpus, group-aware split -> data/processed_v3 $(date +%H:%M)"
$PY paper1/scripts/integrate_text_corpora.py --output-dir data/processed_v3
echo "== [d5] Incidents1M positives-only image set (downloads; dead URLs are skipped) $(date +%H:%M)"
$PY paper1/scripts/build_incidents1m_clean.py --workers 16
echo "== DATA DONE $(date +%F_%H:%M)"
