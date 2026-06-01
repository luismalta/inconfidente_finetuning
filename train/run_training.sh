#!/usr/bin/env bash
# Treino QLoRA do Qwen3-14B com axolotl, ponta a ponta, via uv.
#   1. uv sync            -> cria .venv e instala axolotl/torch/bitsandbytes
#   2. axolotl preprocess -> tokeniza + empacota o dataset
#   3. axolotl train      -> treino QLoRA (adapter salvo em outputs/)
#   4. axolotl merge-lora -> funde adapter no modelo base -> outputs/.../merged
#
# Smoke test (sem treinar 1 época inteira):
#   SMOKE=1 ./run_training.sh    # roda preprocess + 10 passos de treino
#
# Em OOM: editar qwen3-14b-din.yml (lora_r: 16 ou sample_packing: false).
set -euo pipefail
cd "$(dirname "$0")"

# Desliga a telemetria do axolotl: além de privacidade, evita um bug de
# packaging (whitelist.yaml ausente do wheel) que só é acionado com tracking on.
export AXOLOTL_DO_NOT_TRACK=1
# Reduz fragmentação de VRAM — crítico em 16 GB com o 14B 4-bit (sem isto o
# upcast dos embeddings estoura por margem mínima na carga do modelo).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Parametrizável por env (gen2: CONFIG=qwen2.5-coder-14b-din-dpo.yml). Defaults = gen1.
CONFIG="${CONFIG:-qwen3-14b-din.yml}"
OUT_DIR="${OUT_DIR:-./outputs/qwen3-14b-din}"

echo ">>> [1/4] uv sync"
uv sync

echo ">>> [2/4] axolotl preprocess"
uv run axolotl preprocess "$CONFIG"

if [[ "${SMOKE:-0}" == "1" ]]; then
  echo ">>> [3/4] axolotl train (SMOKE: --max-steps 10)"
  uv run axolotl train "$CONFIG" --max-steps 10
  echo ">>> SMOKE concluído — pulando merge. Rode sem SMOKE para o treino completo."
  exit 0
fi

echo ">>> [3/4] axolotl train"
uv run axolotl train "$CONFIG"

# merge via script próprio: o `axolotl merge-lora` quebra com peft>=0.19.
echo ">>> [4/4] merge LoRA -> ${OUT_DIR}/merged"
uv run python merge_lora.py

echo ">>> OK. Modelo HF merged em ${OUT_DIR}/merged"
echo ">>> Próximo passo: ./export_gguf.sh"
