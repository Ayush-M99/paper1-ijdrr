#!/usr/bin/env bash
# Paper 1 -- v3 full re-run on the corrected data. Resumable (each step skips finished outputs).
#
# Fixes vs v2:
#   * corpus data/processed_v3: no ACL_ICWSM double-load, ACL dev splits added,
#     group-aware split (identical normalised text never crosses train/val/test)
#   * image encoder: Incidents1M POSITIVE labels only, 5 classes (adds tornado),
#     + collapsed/damaged -> earthquake, burned -> wildfire (secondary tags)
#   * val/test DataLoaders keep workers alive between epochs (speed only)
#
# Steps (single GPU, sequential):
#   1 clean TAPT (train+val text of v3)            2 wait for clean images -> 5-class encoder
#   3 transductive TAPT (corpus incl. test text)   4 2x2 factorial x 3 seeds + leak (13 runs)
#   5 LOEO splits + 16 runs + zero-shot wildfire   6 late-fusion probe (all LOEO + main runs)
# Outputs: models/paper1_v3/...
# Run from repo root:  bash paper1/scripts/run_p1_v3.sh
set -uo pipefail
export P1_DATA=data/processed_v3 P1_LOEO_OUT=data/loeo_v3
PY="${PY:-python}"; OUT=models/paper1_v3; CFGDIR=paper1/config/_runs_v3; BASE=paper1/config/config_v3.yaml
mkdir -p "$OUT/preds" "$OUT/loeo/late_fusion" "$OUT/late_fusion" "$CFGDIR/loeo" logs
INC=models/domain/efficientnet_b0_incidents1m_clean5.pt
INCFULL=models/domain/efficientnet_b0_incidents1m_clean5.full.pt
TAPT=models/domain/distilbert_tapt_v3_trainonly
LEAK=models/domain/distilbert_tapt_v3_leak
IMGDIR=data/incidents1m/5class_clean

echo "== [0] start $(date +%F_%H:%M)"


[ -f "$IMGDIR/stats.json" ] || { echo "clean Incidents1M set missing: run paper1/scripts/run_p1_v3_data.sh first"; exit 1; }
$PY paper1/scripts/clean_incidents1m_collisions.py
$PY paper1/scripts/remove_incidents1m_crisismmd_overlap.py 2>&1 | grep -v -i warn   # encoder must not see CrisisMMD photos
# data gate ALWAYS runs (also on resume), before anything reads the corpus for training
echo "== [gate] data checks $(date +%H:%M)"
$PY paper1/scripts/p1_v3_checks.py --stage data > logs/v3_gate_data.log 2>&1 \
    || { echo "DATA GATE FAILED - see logs/v3_gate_data.log"; tail -25 logs/v3_gate_data.log; exit 1; }
if [ ! -f "$TAPT/config.json" ]; then
  echo "== [1] clean TAPT $(date +%H:%M)"
  P1_TAPT_CORPUS=data/text_ssl/crisis_corpus_v3_trainonly.txt $PY paper1/scripts/build_tapt_corpus_trainonly.py
  $PY paper1/scripts/pretrain_tapt.py --corpus data/text_ssl/crisis_corpus_v3_trainonly.txt --output "$TAPT" --seed 42 \
      > logs/v3_tapt_trainonly.log 2>&1 || { echo "TAPT FAILED"; exit 1; }
fi

if [ ! -f "$INCFULL" ]; then
  echo "== [2] Incidents1M clean 5-class fine-tune $(date +%H:%M)"
  $PY paper1/scripts/finetune_image_incidents1m.py --images-dir "$IMGDIR/images" \
      --classes earthquake flood wildfire hurricane tornado \
      --epochs 10 --batch-size 64 --workers 4 --seed 42 --output "$INC" \
      > logs/v3_incidents1m_clean5.log 2>&1 || { echo "FINETUNE FAILED"; exit 1; }
fi

if [ ! -f "$LEAK/config.json" ]; then
  echo "== [3] transductive TAPT $(date +%H:%M)"
  $PY paper1/scripts/build_text_ssl_corpus.py --v2-splits "$P1_DATA/splits_preprocessed" \
      --output data/text_ssl/crisis_corpus_v3_leak.txt > logs/v3_leak_corpus.log 2>&1
  $PY paper1/scripts/pretrain_tapt.py --corpus data/text_ssl/crisis_corpus_v3_leak.txt --output "$LEAK" --seed 42 \
      > logs/v3_tapt_leak.log 2>&1 || { echo "LEAK TAPT FAILED"; exit 1; }
fi

mkcfg () {  # mkcfg <out.yaml> <run> <text_ckpt|null> <img_ckpt|null> <data_dir> <results_dir>
  $PY - "$@" <<'PYEOF'
import sys, yaml
out, r, tc, ic, data, res = sys.argv[1:]
c = yaml.safe_load(open('paper1/config/config_v3.yaml'))
c['PATHS']['PROCESSED_DATA'] = data
f = c['FUSION_MODEL']
f['TEXT_ENCODER_CKPT'] = None if tc == 'null' else tc
f['IMAGE_ENCODER_CKPT'] = None if ic == 'null' else ic
f['SAVE_SUBPATH'] = f'trained/p1v3_{r}'
f['EVAL_RESULTS_PATH'] = f'{res}/{r}_standard.json'
open(out, 'w').write(yaml.safe_dump(c, sort_keys=False))
PYEOF
}

run () {  # run <text:base|tapt|leak> <img:in1k|inc> <seed>   (crash-resumable per step)
  local T=$1 I=$2 S=$3 R="$1_$2_s$3" CFG="$CFGDIR/$1_$2_s$3.yaml" L="logs/p1v3_$1_$2_s$3.log"
  local DONE=1
  for f in "$OUT/${R}_hard_split.json" "$OUT/${R}_joplin.json" "$OUT/${R}_acl_icwsm.json" "$OUT/${R}_heldout_dedup.json"; do
    [ -s "$f" ] || DONE=0; done
  [ "$I" = inc ] && [ ! -s "$OUT/late_fusion/$R.json" ] && DONE=0
  [ $DONE = 1 ] && { echo "skip $R"; return; }
  local TC=null IC=null
  [ "$T" = tapt ] && TC=$TAPT; [ "$T" = leak ] && TC=$LEAK; [ "$I" = inc ] && IC=$INC
  mkcfg "$CFG" "$R" "$TC" "$IC" "$P1_DATA" "$OUT"
  if [ ! -s "$OUT/${R}_standard.json" ]; then          # written last by train_fusion_model -> training finished
    echo "== $R train $(date +%H:%M)"
    $PY scripts/train_fusion_model.py --config "$CFG" --seed "$S" > "$L" 2>&1 || { echo "FAILED train $R"; return; }
  else echo "   $R already trained (resume)"; echo "== resume $(date +%F_%H:%M)" >> "$L"; fi
  [ -s "$OUT/${R}_hard_split.json" ] || $PY scripts/evaluate_hard_split.py --config "$CFG" --output "$OUT/${R}_hard_split.json" \
      --dump-preds "$OUT/preds/dedup_${R}_preds.json" >> "$L" 2>&1 || echo "FAILED hard $R"
  [ -s "$OUT/${R}_joplin.json" ] || $PY scripts/evaluate_joplin_tornado.py --config "$CFG" \
      --test-file "$P1_DATA/cross_event_test/joplin_tornado_test.json" --output "$OUT/${R}_joplin.json" >> "$L" 2>&1 || echo "FAILED joplin $R"
  if [ ! -s "$OUT/${R}_acl_icwsm.json" ]; then
    [ -f models/acl_icwsm_evaluation_results.json ] && cp models/acl_icwsm_evaluation_results.json "$OUT/_acl_backup.json"
    $PY scripts/evaluate_acl_icwsm.py --config "$CFG" >> "$L" 2>&1 \
        && mv models/acl_icwsm_evaluation_results.json "$OUT/${R}_acl_icwsm.json" || echo "FAILED acl $R"
    [ -f "$OUT/_acl_backup.json" ] && cp "$OUT/_acl_backup.json" models/acl_icwsm_evaluation_results.json
  fi
  [ -s "$OUT/${R}_heldout_dedup.json" ] || $PY paper1/scripts/p1_heldout_dedup_eval.py --config "$CFG" \
      --output "$OUT/${R}_heldout_dedup.json" >> "$L" 2>&1 || echo "FAILED heldout-dedup $R"
  if [ "$I" = inc ] && [ ! -s "$OUT/late_fusion/$R.json" ]; then
    $PY paper1/scripts/p1_late_fusion.py --config "$CFG" --img-ckpt "$INCFULL" \
        --output "$OUT/late_fusion/$R.json" >> "$L" 2>&1 || echo "FAILED late $R"
  fi
  grep -c FATAL "$L" | xargs -I{} echo "   $R FATAL lines: {}"
}

echo "== [4] factorial $(date +%H:%M)"
for S in 42 123 456; do run tapt inc $S; done
for S in 42 123 456; do run base inc $S; done
for S in 42 123 456; do run tapt in1k $S; done
for S in 42 123 456; do run base in1k $S; done
run leak inc 42
echo "== FACTORIAL DONE $(date +%H:%M)"

echo "== [5] LOEO $(date +%H:%M)"
[ -f "$P1_LOEO_OUT/folds.json" ] || $PY paper1/scripts/build_loeo_splits.py
[ -f "$P1_LOEO_OUT/california_wildfires_zs/splits_preprocessed/test.json" ] || $PY paper1/scripts/build_wildfire_zeroshot_split.py
loeo () {  # loeo <event> <img:inc|in1k>   (crash-resumable per step)
  local E=$1 I=$2 R="$1_$2_s42" CFG="$CFGDIR/loeo/$1_$2_s42.yaml" L="logs/p1v3_loeo_$1_$2_s42.log"
  local IC=null; [ "$I" = inc ] && IC=$INC
  mkcfg "$CFG" "loeo_$R" null "$IC" "$P1_LOEO_OUT/$E" "$OUT/loeo"
  if [ ! -s "$OUT/loeo/loeo_${R}_standard.json" ] && [ ! -s "$OUT/loeo/${R}_hard_split.json" ]; then
    echo "== loeo $R train $(date +%H:%M)"
    $PY scripts/train_fusion_model.py --config "$CFG" --seed 42 > "$L" 2>&1 || { echo "FAILED train $R"; return; }
  fi
  [ -s "$OUT/loeo/${R}_hard_split.json" ] || $PY scripts/evaluate_hard_split.py --config "$CFG" \
      --output "$OUT/loeo/${R}_hard_split.json" >> "$L" 2>&1 || echo "FAILED hard $R"
  [ -s "$OUT/loeo/late_fusion/$R.json" ] || $PY paper1/scripts/p1_late_fusion.py --config "$CFG" --img-ckpt "$INCFULL" \
      --output "$OUT/loeo/late_fusion/$R.json" >> "$L" 2>&1 || echo "FAILED late $R"
}
EVENTS="hurricane_harvey hurricane_irma hurricane_maria mexico_earthquake iraq_iran_earthquake ACL_ICWSM_Nepal_Earthquake srilanka_floods ACL_ICWSM_Queensland_Floods"
for E in $EVENTS; do loeo "$E" inc; done
for E in $EVENTS; do loeo "$E" in1k; done
loeo california_wildfires_zs inc
$PY paper1/scripts/p1_v3_checks.py --stage results > logs/v3_gate_results.log 2>&1; tail -3 logs/v3_gate_results.log
echo "== ALL P1 V3 DONE $(date +%F_%H:%M)"; ls "$OUT"
