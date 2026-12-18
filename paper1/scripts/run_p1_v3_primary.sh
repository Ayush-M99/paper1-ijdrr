#!/usr/bin/env bash
# P1 v3 ablation: Incidents1M encoder trained on primary tags only (no collapsed/damaged/burned).
# Runs AFTER run_p1_v3.sh. Late fusion re-evaluated on existing v3 configs (no fusion retraining).
set -u
cd "$(dirname "$0")/../.."
PY="${PY:-python}"
OUT=models/paper1_v3; CFGDIR=paper1/config/_runs_v3
PRIM=models/domain/efficientnet_b0_incidents1m_primary5.pt
mkdir -p "$OUT/late_fusion_primary" "$OUT/loeo/late_fusion_primary"
echo "== [P] build primary subset $(date +%H:%M)"
$PY paper1/scripts/build_incidents1m_primary_subset.py || exit 1
if [ ! -f "${PRIM%.pt}.full.pt" ]; then
  echo "== [P] fine-tune primary encoder $(date +%H:%M)"
  $PY paper1/scripts/finetune_image_incidents1m.py --images-dir data/incidents1m/5class_primary/images \
     --classes earthquake flood wildfire hurricane tornado --epochs 10 --batch-size 64 --workers 4 --seed 42 \
     --output "$PRIM" > logs/v3_incidents1m_primary5.log 2>&1 || { echo "PRIMARY FINETUNE FAILED"; exit 1; }
fi
for CFG in "$CFGDIR"/loeo/*_inc_s42.yaml "$CFGDIR"/tapt_inc_s42.yaml; do
  R=$(basename "$CFG" .yaml)
  case "$CFG" in */loeo/*) O="$OUT/loeo/late_fusion_primary/$R.json";; *) O="$OUT/late_fusion_primary/$R.json";; esac
  [ -f "$O" ] && continue
  echo "== [P] late fusion $R $(date +%H:%M)"
  $PY paper1/scripts/p1_late_fusion.py --config "$CFG" --img-ckpt "${PRIM%.pt}.full.pt" --output "$O" \
     >> logs/p1v3_primary.log 2>&1 || echo "FAILED primary late $R"
done
echo "ALL P1 V3 PRIMARY DONE $(date +%H:%M)"
