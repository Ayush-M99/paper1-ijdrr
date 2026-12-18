#!/usr/bin/env bash
# Paper 1 v3 -- re-evaluate every saved model with the STRICT stripping rule
# (paper1/scripts/p1_strict_strip.py). Evaluation only: no training. Outputs mirror
# models/paper1_v3/ under models/paper1_v3/strict/. Resumable: existing outputs are skipped.
# Run AFTER run_p1_v3.sh and run_p1_v3_primary.sh have finished.
set -u
cd "$(dirname "$0")/../.."
export P1_DATA=data/processed_v3 P1_LOEO_OUT=data/loeo_v3
PY="${PY:-python}"; OUT=models/paper1_v3; ST=$OUT/strict; CFGDIR=paper1/config/_runs_v3
INCFULL=models/domain/efficientnet_b0_incidents1m_clean5.full.pt
PRIMFULL=models/domain/efficientnet_b0_incidents1m_primary5.full.pt
W="$PY paper1/scripts/p1_strict_run.py"
L=logs/p1v3_strict.log
mkdir -p "$ST/late_fusion" "$ST/loeo/late_fusion" "$ST/late_fusion_primary" "$ST/loeo/late_fusion_primary"
echo "== [S] strict re-evaluation start $(date +%F_%H:%M)"
for CFG in "$CFGDIR"/*_s*.yaml; do
  R=$(basename "$CFG" .yaml)
  [ -s "$OUT/${R}_standard.json" ] || { echo "SKIP $R (no trained model)"; continue; }
  echo "== [S] $R $(date +%H:%M)"
  [ -s "$ST/${R}_hard_split.json" ] || $W scripts/evaluate_hard_split.py --config "$CFG" \
      --output "$ST/${R}_hard_split.json" >> "$L" 2>&1 || echo "FAILED strict hard $R"
  [ -s "$ST/${R}_heldout_dedup.json" ] || $W paper1/scripts/p1_heldout_dedup_eval.py --config "$CFG" \
      --output "$ST/${R}_heldout_dedup.json" >> "$L" 2>&1 || echo "FAILED strict heldout $R"
  case "$R" in *_inc_*)
    [ -s "$ST/late_fusion/$R.json" ] || $W paper1/scripts/p1_late_fusion.py --config "$CFG" --img-ckpt "$INCFULL" \
        --output "$ST/late_fusion/$R.json" >> "$L" 2>&1 || echo "FAILED strict late $R";;
  esac
done
for CFG in "$CFGDIR"/loeo/*_s42.yaml; do
  R=$(basename "$CFG" .yaml)
  [ -s "$OUT/loeo/${R}_hard_split.json" ] || { echo "SKIP loeo $R (not evaluated)"; continue; }
  echo "== [S] loeo $R $(date +%H:%M)"
  [ -s "$ST/loeo/${R}_hard_split.json" ] || $W scripts/evaluate_hard_split.py --config "$CFG" \
      --output "$ST/loeo/${R}_hard_split.json" >> "$L" 2>&1 || echo "FAILED strict hard $R"
  [ -s "$ST/loeo/late_fusion/$R.json" ] || $W paper1/scripts/p1_late_fusion.py --config "$CFG" --img-ckpt "$INCFULL" \
      --output "$ST/loeo/late_fusion/$R.json" >> "$L" 2>&1 || echo "FAILED strict late $R"
done
if [ -f "$PRIMFULL" ]; then
  for CFG in "$CFGDIR"/loeo/*_inc_s42.yaml "$CFGDIR"/tapt_inc_s42.yaml; do
    R=$(basename "$CFG" .yaml)
    case "$CFG" in */loeo/*) O="$ST/loeo/late_fusion_primary/$R.json";; *) O="$ST/late_fusion_primary/$R.json";; esac
    [ -s "$O" ] || $W paper1/scripts/p1_late_fusion.py --config "$CFG" --img-ckpt "$PRIMFULL" --output "$O" \
        >> "$L" 2>&1 || echo "FAILED strict primary late $R"
  done
fi
echo "== [S] strict FATAL lines: $(grep -c FATAL $L)"
$PY paper1/scripts/p1_v3_checks.py --stage strict > logs/v3_gate_strict.log 2>&1; tail -3 logs/v3_gate_strict.log
$PY paper1/scripts/p1_tables.py > logs/p1_tables_last.log 2>&1; tail -1 logs/p1_tables_last.log
echo "== ALL P1 V3 STRICT DONE $(date +%F_%H:%M)"
