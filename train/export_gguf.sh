#!/usr/bin/env bash
# Converte o modelo HF merged (saída de run_training.sh) para GGUF e gera o
# Modelfile para servir no Ollama. Quantização configurável via --quant.
#
# Uso:
#   ./export_gguf.sh                   # default: q4_k_m (via q8_0 intermediário)
#   ./export_gguf.sh --quant q4_k_m    # idem
#   ./export_gguf.sh --quant q8_0      # mantém o q8_0 como final (sem requantize)
#   ./export_gguf.sh --name custom     # muda o stem do arquivo (default: qwen3-14b-din)
#
# Pré-requisito: ./run_training.sh já gerou outputs/qwen3-14b-din/merged
# Usa llama.cpp (clonado em ./llama.cpp na primeira execução).
set -euo pipefail
cd "$(dirname "$0")"

QUANT="q4_k_m"
NAME="qwen3-14b-din"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quant) QUANT="$2"; shift 2 ;;
    --name)  NAME="$2"; shift 2 ;;
    *) echo "Flag desconhecida: $1" >&2; exit 2 ;;
  esac
done

# Normaliza para minúsculas/maiúsculas conforme uso.
QUANT_LC="${QUANT,,}"
QUANT_UC="${QUANT^^}"

MERGED_DIR="${MERGED_DIR:-./outputs/qwen3-14b-din/merged}"
LLAMA_DIR="./llama.cpp"
# Intermediário q8_0 (~15 GB): praticamente sem perda e cabe junto com o merged.
Q8_GGUF="${NAME}-q8_0.gguf"
FINAL_GGUF="${NAME}-${QUANT_LC}.gguf"
OLLAMA_MODEL="inconfidente-din"

# --- llama.cpp (conversão + quantização) -----------------------------------
if [[ ! -d "$LLAMA_DIR" ]]; then
  echo ">>> Clonando llama.cpp"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi

# Idempotente: se o q8_0 já existe (re-execução), pula conversão + remoção.
if [[ -f "$Q8_GGUF" ]]; then
  echo ">>> [1-2/5] $Q8_GGUF já existe — pulando conversão"
else
  if [[ ! -d "$MERGED_DIR" ]]; then
    echo "ERRO: nem $Q8_GGUF nem $MERGED_DIR existem. Rode ./run_training.sh." >&2
    exit 1
  fi
  echo ">>> [1/5] convert_hf_to_gguf.py (-> $Q8_GGUF)"
  uv run --with "numpy,sentencepiece,protobuf,transformers,torch,gguf" \
    python "$LLAMA_DIR/convert_hf_to_gguf.py" "$MERGED_DIR" \
    --outfile "$Q8_GGUF" --outtype q8_0

  # Libera o merged HF (~28 GB) — já temos o GGUF q8_0.
  echo ">>> [2/5] removendo merged HF para liberar disco"
  rm -rf "$MERGED_DIR"
fi

# Se o destino final é q8_0, basta renomear (sem requantize) e pular passos 3-4.
if [[ "$QUANT_LC" == "q8_0" ]]; then
  if [[ "$Q8_GGUF" != "$FINAL_GGUF" ]]; then
    mv "$Q8_GGUF" "$FINAL_GGUF"
  fi
  echo ">>> Quantização alvo é q8_0 — pulando requantize"
else
  # llama-quantize: usa binário do sistema se houver, senão builda o llama.cpp.
  echo ">>> [3/5] localizando/buildando llama-quantize"
  QUANT_BIN="$(command -v llama-quantize || true)"
  if [[ -z "$QUANT_BIN" ]]; then
    if [[ ! -x "$LLAMA_DIR/build/bin/llama-quantize" ]]; then
      # Build CPU-only: a quantização não usa GPU e o CUDA Toolkit (nvcc) não
      # está instalado nesta máquina.
      echo ">>> Buildando llama.cpp (cmake, CPU)"
      cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DGGML_CUDA=OFF
      cmake --build "$LLAMA_DIR/build" --target llama-quantize -j
    fi
    QUANT_BIN="$LLAMA_DIR/build/bin/llama-quantize"
  fi

  echo ">>> [4/5] quantizando -> $FINAL_GGUF ($QUANT_LC)"
  # --allow-requantize: o intermediário é q8_0 (já quantizado); o llama.cpp exige
  # essa flag para requantizar. q8_0->q4_k_m (ou outros) é praticamente sem perda.
  "$QUANT_BIN" --allow-requantize "$Q8_GGUF" "$FINAL_GGUF" "$QUANT_UC"
  echo ">>> removendo intermediário $Q8_GGUF"
  rm -f "$Q8_GGUF"
fi

# --- Modelfile para Ollama -------------------------------------------------
echo ">>> [5/5] gerando Modelfile"
cat > Modelfile <<EOF
FROM ./$FINAL_GGUF

TEMPLATE """{{- range \$i, \$_ := .Messages }}
{{- if eq .Role "system" }}<|im_start|>system
{{ .Content }}<|im_end|>
{{ else if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
{{ .Content }}<|im_end|>
{{ end }}
{{- end }}<|im_start|>assistant
"""

PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"
EOF

echo
echo ">>> OK. GGUF: $FINAL_GGUF | Modelfile gerado."
echo ">>> Para servir no Ollama:"
echo "      ollama create $OLLAMA_MODEL -f Modelfile"
echo "      ollama run $OLLAMA_MODEL"
