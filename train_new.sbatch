#!/bin/bash
#SBATCH --job-name=nllb_frs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=aihg.p
#SBATCH --time=3-00:00
#SBATCH --output=nllb-new-%j.log

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
: "${WORK:?Oldenburg WORK is required}"
if (( $# > 1 )) || [[ $# == 1 && $1 != --publish ]]; then
    echo "Usage: sbatch train_new.sbatch [--publish]" >&2
    exit 2
fi
module load hpc-env/13.1 CUDA Anaconda3 git GCC/13.1.0
source "${NLLB_VENV:-$WORK/oostfraeisk_llm/venv}/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
root="$WORK/oostfraeisk-training"
run="$root/${SLURM_JOB_ID:?}"
export HF_HUB_CACHE="$root/cache/hub" HF_XET_CACHE="$root/cache/xet"
export HF_HUB_DISABLE_XET=1 TORCH_HOME="$root/cache/torch"
export XDG_CACHE_HOME="$root/cache" HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$root/cache"
mkdir "$run"
echo "Run directory: $run"
git rev-parse HEAD > "$run/source-revision.txt"
python nllb_model/check_training_env.py --require-cuda --require-bf16
python -c 'import accelerate, transformers, sacrebleu, sentencepiece, huggingface_hub'
if (( $# )); then
    python -c 'from huggingface_hub import HfApi; HfApi(token=True).whoami()'
fi

repo=VanModers114/East_Frisian_NLLB_Model
revision=$(python -c 'import sys; from huggingface_hub import HfApi; print(HfApi().model_info(sys.argv[1], revision="main").sha)' "$repo")
if [[ ! "$revision" =~ ^[0-9a-f]{40}$ || -d "$repo" ]]; then
    echo "Could not pin the Hub baseline, or a local directory shadows the Hub ID" >&2
    exit 1
fi
echo "Published revision: $revision"
benchmark="$PWD/validation data"
evaluate=(python nllb_model/validator.py --validation-path "$benchmark" --results-path "$run/validation.txt")
"${evaluate[@]}" --model-path "$repo" --revision "$revision" --predictions-path "$run/baseline.json"

python nllb_model/trainer.py --output-dir "$run/model" --checkpoint-dir "$run/checkpoints" \
    --validation-path "$benchmark" --batch-size 16 --gradient-accumulation-steps 4

"${evaluate[@]}" --model-path "$run/model" --fingerprint-export --predictions-path "$run/candidate.json"
python nllb_model/upload_model.py "$run" "$@"
