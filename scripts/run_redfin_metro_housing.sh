#!/usr/bin/env bash
# set -euo pipefail intentionally left off -- same reasoning as run_all.sh:
# one model failing shouldn't stop the rest of the sweep.
#
# redfin_metro_housing has no graph.npz (see configs/dataset/redfin_metro_housing.yaml),
# so MODELS below only lists models with requires_graph=False -- anything
# else (dcrnn, stgcn, stsgcn, stllm_plus, stgformer, d2stgnn, aist, cast,
# stexplainer, astgcn, gc_moe) would hard-error with "requires graph.path to
# be set", so they're left out rather than attempted. graph_wavenet IS
# included below despite being a "graph" model by name -- its own
# requires_graph=False in this codebase, because the paper itself defines
# an adaptive-only mode (--aptonly): with no predefined graph it runs on
# its self-adaptive adjacency alone, so it's as graph-free as agcrn/stid.
#
# mtgnn is deliberately left out even though requires_graph=False there too:
# its dilated-inception temporal conv uses kernel sizes up to 7 with
# dilation up to 2 (effective padding up to 12), which against this
# dataset's seq_len=4 window means most of those branches see nothing but
# zero-padding -- a genuine architectural mismatch for such a short
# lookback, not just an untested combination.

DATASET="redfin_metro_housing"
WINDOW="w4_h4"   # from configs/dataset/redfin_metro_housing.yaml's window.seq_len/pred_len

MODELS=(
  # -- plain per-node deep baselines (no graph needed at all) --
  "dlinear"
  "patchtst"
  "itransformer"
  "timemixer"

  # -- graph-free GNN baselines (requires_graph=False; run with graph.path: null) --
  "graph_wavenet"   # runs adaptive-only (no predefined graph) -- see note above
  "stid"
  "staeformer"
  "gman"
  "testam"

  # -- optional: heavier foundation-model wrappers. Need extra deps not in
  # core requirements.txt (transformers / chronos-forecasting / timesfm) --
  # uncomment once installed.
  # "gpt4ts"
  # "timellm"
  # "chronos_zero"
  # "timesfm_zero"
)

for MODEL in "${MODELS[@]}"; do
  echo "Launching dataset=${DATASET}, model=${MODEL}"
  python scripts/run_one.py \
    --model "${MODEL}" \
    --dataset "${DATASET}" \
    --device cuda
done

# ensemble_st / xgb_stack's own default sub_models list includes dcrnn
# (requires_graph=True) -- use the *_nograph model configs instead
# (configs/models/ensemble_st_nograph.yaml / xgb_stack_nograph.yaml), which
# swap it for agcrn (graph_wavenet needs no swap; mtgnn is dropped -- see
# the MODELS comment above). Each still registers its run under the plain
# "ensemble_st"/"xgb_stack" name (that's model.name inside the yaml, not
# the --model filename).
for MODEL in "ensemble_st_nograph" "xgb_stack_nograph"; do
  echo "Launching dataset=${DATASET}, model=${MODEL}"
  python scripts/run_one.py \
    --model "${MODEL}" \
    --dataset "${DATASET}" \
    --device cuda
done

echo "Building case library for ${DATASET} (${WINDOW})..."
python scripts/build_case_library.py \
  --dataset "${DATASET}" --window "${WINDOW}" \
  --models ar_univariate arima ardl rf xgb dlinear rnn lstm patchtst itransformer \
           timemixer informer autoformer fedformer agcrn graph_wavenet stid staeformer \
           gman testam ensemble_st xgb_stack \
  --out-dir "runs/${DATASET}/${WINDOW}/case_library"

echo "Generating report for ${DATASET} (${WINDOW})..."
python scripts/make_report.py \
  --runs "runs/${DATASET}/${WINDOW}" \
  --out "runs/${DATASET}/${WINDOW}/report.csv"

echo "All jobs finished."
