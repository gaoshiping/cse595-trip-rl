# Source after activating your Conda or virtualenv environment:
#   source scripts/env.sh
# Set PY and HF_HOME beforehand to use another interpreter or model cache.
export PY="${PY:-$(command -v python || command -v python3)}"
if [[ -z "$PY" ]]; then
  echo 'Python was not found. Activate the project environment first.' >&2
  return 1
fi
# Conda's shared libraries are needed by some CUDA/PyTorch installations.
if [[ -n "${CONDA_PREFIX:-}" && -d "$CONDA_PREFIX/lib" ]]; then
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"
# Hugging Face uses its normal cache location unless HF_HOME is already set.
# Set HF_HUB_OFFLINE=1 only after downloading the model.
