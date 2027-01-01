#!/bin/bash
# vLLM server for datalab-to/lift on Apple Silicon (vllm-metal in ~/.venv-vllm-metal).
# Install: curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh | bash -s -- --stable
# Weights (19 GB): ~/.venv-vllm-metal/bin/hf download datalab-to/lift
# Bound to localhost: the server has no authentication. max_pixels is lift's client-side cap (1088x1408), up from its
# launcher's 861696, so 150-dpi pages are not shrunk again.
exec "${VLLM_METAL_VENV:-$HOME/.venv-vllm-metal}/bin/vllm" serve datalab-to/lift \
  --served-model-name lift --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --max-model-len 32768 --max-num-seqs 2 \
  --mm-processor-kwargs '{"min_pixels": 3136, "max_pixels": 1531904}' "$@"
