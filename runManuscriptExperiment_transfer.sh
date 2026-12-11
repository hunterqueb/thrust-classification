#!/bin/bash
# Transfer learning, LEO -> GEO and LEO -> MEO, both tasks (whole-trajectory and in-sequence), all six
# models. Each model is pretrained on SRC_ORBIT's SRC_RATIO split, then fine-tuned on each target's
# TGT_RATIO split and evaluated on that target's test split (val = train ratio, test = the rest):
#   LSTM/Mamba/Transformer/CNN  start from the source weights, Adam at FT_LR
#   LightGBM                    keeps boosting (30 more trees) from the source booster
#   MiniRocket                  keeps the source kernels; ridge head pulled toward the source head
# Source models are cached under gmat/data/<task>/<src>/<P>min-<n>/weights/ (pretrain.txt there logs
# each fit), so the second target reuses the first one's pretraining.
#
# Logs: the target orbit's directory, stem tagged Train_<n tgt>_FT<src><n src>_, e.g.
#   gmat/data/seqClassification/geo/30min-1500/30min1500Energy_J2Energy_OE_Train_60_FTleo600_EvalTest_Seed0.log
# The aggregators label that arm "leo600-ft -> geo" (aggregateManuscript._config), so it never averages
# into the target-only run. BASELINE=1 also runs the target-only arms at TGT_RATIO through the normal
# sweeps, so the --subset Train_<n tgt> tables put fine-tuned and from-scratch side by side.
#
# End to end: runs -> parse -> in-sequence CIs -> combined tables in gmat/data/seqClassification/$OUT_DIR.
# Resumable: a cell whose log carries the completion marker (and whose last score file exists) is skipped.
#   SRC_ORBIT  source orbit (default leo)        SRC_RATIO  source train ratio (default 0.1)
#   TARGETS    target orbits (default "geo meo") TGT_RATIO  target train ratio (default 0.01)
#   FT_LR      neural fine-tune lr (default 1e-4)
#   BASELINE   1 = also run target-only arms at TGT_RATIO (default 1)
#   OUT_DIR    tables dir, relative to gmat/data/seqClassification or absolute (default manuscript_tables_transfer)
#   N_BOOT     bootstrap replicates (default 2000)
#   SYSTEMS PROP_MINS SEEDS FEATS CONFORMAL EXTRA EXTRA_TOK PYTHON DRY_RUN SKIP_PARSE  as in the sweeps
#
# MUST run from the repo root. Smoke test (OnePass_ logs are dropped by every aggregator, so the real
# tables are untouched; the OnePass_ source models cache separately too):
#   SEEDS=0 PROP_MINS=10 FEATS=phys EXTRA=--one-pass EXTRA_TOK=OnePass_ BASELINE=0 \
#     OUT_DIR=/tmp/transfer_smoke N_BOOT=50 ./runManuscriptExperiment_transfer.sh
set -euo pipefail

SRC_ORBIT="${SRC_ORBIT:-leo}"
SRC_RATIO="${SRC_RATIO:-0.1}"
TGT_RATIO="${TGT_RATIO:-0.01}"
TARGETS="${TARGETS:-geo meo}"
FT_LR="${FT_LR:-1e-4}"
BASELINE="${BASELINE:-1}"
OUT_DIR="${OUT_DIR:-manuscript_tables_transfer}"
N_BOOT="${N_BOOT:-2000}"
export SYSTEMS="${SYSTEMS:-1500}"
export PROP_MINS="${PROP_MINS:-10 30 100}"
export SEEDS="${SEEDS:-0 1 2}"
export FEATS="${FEATS:-eci phys ladder}"
export CONFORMAL="${CONFORMAL-0.05}"   # empty = off
export EXTRA="${EXTRA:-}"
export EXTRA_TOK="${EXTRA_TOK:-}"      # MUST mirror what EXTRA adds to strAdd, e.g. "OnePass_"
export PYTHON="${PYTHON:-python}"
export DRY_RUN="${DRY_RUN:-0}"
SKIP_PARSE="${SKIP_PARSE:-0}"
case "$OUT_DIR" in
    /*) ;;
    *)  OUT_DIR="$PWD/gmat/data/seqClassification/$OUT_DIR" ;;
esac

for t in $TARGETS; do
    [ "$t" != "$SRC_ORBIT" ] || { echo "target $t equals SRC_ORBIT" >&2; exit 1; }
done

# Train_ token, exactly as the training scripts compute it (int(4*ratio*systems), none at 0.7).
train_tok() { awk -v r="$1" -v n="$SYSTEMS" 'BEGIN { if (r != 0.7) printf "Train_%d_", 4 * r * n }'; }
TGT_TOK=$(train_tok "$TGT_RATIO")
FT_TOK="FT${SRC_ORBIT}$(awk -v r="$SRC_RATIO" -v n="$SYSTEMS" 'BEGIN { printf "%d", 4 * r * n }')_"
SUBSET="${TGT_TOK%_}"
[ -n "$SUBSET" ] || { echo "TGT_RATIO=0.7 leaves no Train_ token to aggregate by; pick another ratio" >&2; exit 1; }

COMMON_FT=(--systems "$SYSTEMS" --standardize --eval-test --train_ratio "$TGT_RATIO"
           --pretrain-orbit "$SRC_ORBIT" --pretrain-ratio "$SRC_RATIO" --ft-lr "$FT_LR"
           --transformer --cnn --minirocket --save)
[ -n "$CONFORMAL" ] && COMMON_FT+=(--conformal "$CONFORMAL")

FAILED=""
DONE=0
SKIPPED=0

run_one() {   # task target feat propMin seed
    local task=$1 tgt=$2 feat=$3 propMin=$4 seed=$5
    local feat_args=() feat_tok="" script dir stem marker last task_args=()
    case "$feat" in
        phys)   feat_args=(--OE --energy --j2-energy);                    feat_tok="Energy_J2Energy_OE_" ;;
        ladder) feat_args=(--OE --energy --j2-energy --residual-ladder); feat_tok="Energy_J2Energy_ResidLadder3_OE_" ;;
        eci) ;;
        *) echo "unknown FEATS value: $feat" >&2; return 1 ;;
    esac
    # Stems mirror each script's strAdd: features, Norm|Std, OnePass, Train, FT, EvalTest, Seed.
    if [ "$task" = total ]; then
        script=scripts/two_body/mambaTimeSeriesClassificationGMATThrusts.py
        dir=gmat/data/classification
        stem="${propMin}min${SYSTEMS}SeqData_${feat_tok}Std_${EXTRA_TOK}${TGT_TOK}${FT_TOK}EvalTest_Seed${seed}"
        task_args=(--seq-data)
        marker="1D-CNN (InceptionTime) Inference Time"; last=""
        [ -n "$CONFORMAL" ] && { marker="1D-CNN (InceptionTime) Uncertainty"; last="1D_CNN_InceptionTime.npz"; }
    else
        script=scripts/two_body/mambaTimeSeriesSeqClassificationGMATThrusts.py
        dir=gmat/data/seqClassification
        stem="${propMin}min${SYSTEMS}${feat_tok}${EXTRA_TOK}${TGT_TOK}${FT_TOK}EvalTest_Seed${seed}"
        task_args=(--mode joint --loss-scheme inverse)
        marker="MiniRocket (joint) Validation"; last=""
        [ -n "$CONFORMAL" ] && { marker="MiniRocket Joint Uncertainty"; last="MiniRocket_Joint.npz"; }
    fi
    local log="${dir}/${tgt}/${propMin}min-${SYSTEMS}/${stem}.log"
    local scores="${dir}/${tgt}/${propMin}min-${SYSTEMS}/scores/${stem}/${last}"
    if [ -f "$log" ] && grep -q "$marker" "$log" && { [ -z "$last" ] || [ -f "$scores" ]; }; then
        echo "[skip] $task $stem"
        SKIPPED=$((SKIPPED + 1))
        return 0
    fi

    echo "=========== $task ${SRC_ORBIT}->${tgt} fine-tune | ${feat} | ${propMin}min | seed ${seed} | ${stem}"
    if [ "$DRY_RUN" = 1 ]; then
        echo "          would write $log"
        return 0
    fi
    if "$PYTHON" "$script" "${COMMON_FT[@]}" "${task_args[@]}" \
            --orbit "$tgt" --propMin "$propMin" --seed "$seed" \
            ${feat_args[@]+"${feat_args[@]}"} ${EXTRA}; then
        DONE=$((DONE + 1))
    else
        echo "[FAIL] $task $stem"
        FAILED="${FAILED} ${task}:${stem}"
    fi
}

# Seed outermost (a complete single-seed set lands first); targets innermost, so the second target of
# a cell hits the source cache the first one just filled.
for seed in $SEEDS; do
  for propMin in $PROP_MINS; do
    for feat in $FEATS; do
      for task in total seq; do
        for tgt in $TARGETS; do
          run_one "$task" "$tgt" "$feat" "$propMin" "$seed"
        done
      done
    done
  done
done
echo
echo "fine-tune: ran=${DONE} skipped=${SKIPPED}"
[ -n "$FAILED" ] && echo "FAILED:${FAILED}"

# Target-only reference at the same ratio, through the normal sweeps (they skip their own parse step
# when TRAIN_RATIO != 0.7).
if [ "$BASELINE" = 1 ]; then
    BASE_ARMS=$(for t in $TARGETS; do printf '%s:%s ' "$t" "$t"; done)
    TRAIN_RATIO="$TGT_RATIO" ARMS="$BASE_ARMS" ./runManuscriptTotal.sh
    TRAIN_RATIO="$TGT_RATIO" ARMS="$BASE_ARMS" ./runManuscriptInSeq.sh
fi

if [ "$SKIP_PARSE" = 1 ] || [ "$DRY_RUN" = 1 ]; then exit 0; fi

# Group CSVs from every log under each target's directory; --subset picks the TGT_RATIO runs back out.
(cd gmat/data/classification && for t in $TARGETS; do
    "$PYTHON" displayLogData.py . --group-dir "$t/" --group-name manuscript
done)
(cd gmat/data/seqClassification && for t in $TARGETS; do
    "$PYTHON" displaySeqLogData.py . --group-dir "$t/" --group-name manuscript
done)

# In Sequence CIs from the saved scores (the Total Sequence ones come straight from the logs).
"$PYTHON" scripts/two_body/uncertaintyReport.py --task seq --subset "$SUBSET" --n-boot "$N_BOOT" \
    --out-dir "$OUT_DIR"
(cd gmat/data/seqClassification &&
    "$PYTHON" aggregateManuscriptCombined.py --ci --subset "$SUBSET" --n-boot "$N_BOOT" --out-dir "$OUT_DIR")
