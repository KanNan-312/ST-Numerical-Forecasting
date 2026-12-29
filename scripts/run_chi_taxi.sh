#!/bin/bash
# Single-dataset version of run_all.sh, scoped to chi_taxi -- same MODELS
# list, same case-library + report steps. Also a self-contained PBS job:
# submit it directly on the HPC with
#
#   qsub scripts/run_chi_taxi.sh
#
# or run it locally/interactively with
#
#   bash scripts/run_chi_taxi.sh
#
# Runs straight from $PBS_O_WORKDIR (or the current directory, outside
# PBS) -- no scratch copy, no mirroring: reads data/ and writes
# runs/+logs/ in place in the repo. Edit the #PBS resource lines below
# directly for your cluster, and the MODELS array below to change what
# runs.
#
# chi_taxi now has a graph (data/chi_taxi/graph.npz, OpenCity's own
# CHI_TAXI_rn_adj.npy -- see configs/dataset/chi_taxi.yaml), so every model
# in run_all.sh's MODELS list -- including the graph-requiring ones -- is
# runnable here, unlike redfin_metro_housing's graph-free subset.
#
# set -euo pipefail stays off on purpose, same reasoning as run_all.sh: one
# model failing on this dataset shouldn't stop the rest of the sweep.
#
#PBS -N stnf_chi_taxi
#PBS -l ncpus=4
#PBS -l ngpus=1
#PBS -l mem=32gb
#PBS -l walltime=24:00:00
#PBS -j oe
#PBS -k oe
# Uncomment and fill in if your cluster requires picking a queue/project
# code explicitly (check `qstat -Q`, or your facility's docs, for the right
# values -- some clusters route GPU jobs automatically from -l ngpus=N alone):
# #PBS -q <queue_name>
# #PBS -P <project_code>

if [[ -n "${PBS_O_WORKDIR:-}" ]]; then
  cd "${PBS_O_WORKDIR}"
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate spatial-temporal   # edit this name if your conda env is called something else
fi

mkdir -p logs
LOG_FILE="logs/${PBS_JOBID:-local.$$}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1
echo "[setup] host=$(hostname)  job=${PBS_JOBID:-local}  workdir=$(pwd)"

DATASET="chi_taxi"
WINDOW="w12_h12"   # from configs/dataset/chi_taxi.yaml's window.seq_len/pred_len

MODELS=(
  "dcrnn"
  "stgcn"
  "stid"
  "agcrn"
  "graph_wavenet"
  "staeformer"
  "mtgnn"
  "gman"
  "d2stgnn"
  "dlinear"
  "itransformer"
  "patchtst"
  "timemixer"
  "gc_moe"
  "testam"
  "ensemble_st"
  "stacking"
)

for MODEL in "${MODELS[@]}"; do
  echo "Launching dataset=${DATASET}, model=${MODEL}"
  python scripts/run_one.py \
    --model "${MODEL}" \
    --dataset "${DATASET}" \
    --device cuda
done

echo "Building case library for ${DATASET} (${WINDOW})..."
python scripts/build_case_library.py \
  --dataset "${DATASET}" --window "${WINDOW}" \
  --out-dir "runs/${DATASET}/${WINDOW}/case_library"

echo "Generating report for ${DATASET} (${WINDOW})..."
python scripts/make_report.py \
  --runs "runs/${DATASET}/${WINDOW}" \
  --out "runs/${DATASET}/${WINDOW}/report.csv"

echo "All jobs finished."
