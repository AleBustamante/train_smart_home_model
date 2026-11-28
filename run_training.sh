#!/usr/bin/env bash
# Lanza el entrenamiento de forma desatendida. Edita las dos variables de abajo.
set -euo pipefail
cd "$(dirname "$0")"

DATA_REPO="TU_USUARIO/domotica-dataset"            # repo de dataset (o ruta local a chat_tools.jsonl)
MODEL_REPO="TU_USUARIO/lfm25-350m-domotica-lora"   # repo de modelo donde se suben los checkpoints

# Todo (caché de modelos, datasets y el token) queda dentro de esta carpeta, fácil de borrar al terminar.
export HF_HOME="$PWD/.hf_home"
# Token fine-grained con escritura SOLO en los repos del proyecto. Se lee de un archivo local protegido.
export HF_TOKEN="$(cat .hf_token)"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p logs
python train.py --data "$DATA_REPO" --hub-repo "$MODEL_REPO" "$@" 2>&1 | tee -a "logs/train_$(date +%Y%m%d_%H%M%S).log"
