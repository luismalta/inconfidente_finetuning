#!/usr/bin/env bash
# Avalia o EX de um checkpoint treinado no split de DEV (50 questões), via o
# agente DinFinetuned, de forma repetível. É a "régua" da busca de HP da Fase 1
# (§7.1: seleção de learning rate por EX no dev, não pela loss). NÃO treina nada
# e NÃO decide nada — só transforma "adapter treinado" em "EX por dificuldade".
#
# Encadeia ferramentas que já existem:
#   1. merge_lora.py    : adapter LoRA -> modelo HF merged (bf16, CPU)
#   2. export_gguf.sh   : merged -> GGUF q4_k_m (~8.5 GiB; libera o merged)
#   3. lms import       : registra o GGUF no LM Studio (determinístico, hard-link)
#   4. text-to-sql-bench: roda o DEV com DinFinetuned a temp 0 (config_temp0.toml)
#   5. parse + curadoria: extrai EX por nível e salva o artefato (convenção §10)
#
# Invariante (resolve a ambiguidade do identificador no LM Studio): o --name do
# export == o repo do import == <NAME>, então o identificador é sempre
# "<NAME>@<quant>" (pasta == nome do arquivo, como no caso que já funciona).
#
# Uso:
#   ./eval_checkpoint.sh outputs/qwen3-s3-lr1e-4
#   ./eval_checkpoint.sh outputs/qwen3-s3-lr1e-4 --name s3-lr1e-4
#   ./eval_checkpoint.sh outputs/qwen3-s4-orpo --base Qwen/Qwen3-14B --quant q4_k_m
#
# Pré-requisitos: Postgres `transparencia` no ar (o EX executa as SQLs); LM Studio
# com o servidor ativo; o adapter já treinado em <ADAPTER_DIR>.
set -euo pipefail
cd "$(dirname "$0")"                       # train/ (onde vivem merge/export)

TRAIN_DIR="$PWD"
BENCH_DIR="$(cd ../../inconfidente_benchmark && pwd)"
LMS="${LMS:-$HOME/.lmstudio/bin/lms}"
RESULTS_BASE="${RESULTS_BASE:-$HOME/Documents/Resultados}"

# --- args ------------------------------------------------------------------
ADAPTER_DIR=""
NAME=""
BASE="Qwen/Qwen3-14B"                      # base do M* (Fase 0)
QUANT="q4_k_m"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name)  NAME="$2"; shift 2 ;;
    --base)  BASE="$2"; shift 2 ;;
    --quant) QUANT="$2"; shift 2 ;;
    -*)      echo "Flag desconhecida: $1" >&2; exit 2 ;;
    *)       ADAPTER_DIR="$1"; shift ;;
  esac
done

if [[ -z "$ADAPTER_DIR" ]]; then
  echo "ERRO: informe o diretório do adapter. Uso: $0 <ADAPTER_DIR> [--name N]" >&2
  exit 2
fi
ADAPTER_DIR="$(cd "$ADAPTER_DIR" && pwd)"  # normaliza para absoluto
[[ -z "$NAME" ]] && NAME="$(basename "$ADAPTER_DIR")"

QUANT_LC="${QUANT,,}"
# Identificador no LM Studio: cada checkpoint vai para a própria pasta com UM
# único quant → o LM Studio usa só o nome do repo, SEM sufixo @quant (o sufixo
# só aparece quando há múltiplos quants na mesma pasta).
IDENT="${NAME}"
GGUF="${TRAIN_DIR}/${NAME}-${QUANT_LC}.gguf"
MERGED="${ADAPTER_DIR}/merged"

echo ">>> checkpoint : $ADAPTER_DIR"
echo ">>> nome/ident : $NAME -> $IDENT"
echo ">>> base merge : $BASE"

# --- 1. merge LoRA ---------------------------------------------------------
# Idempotente: se o GGUF final já existe, pula merge+export (re-avaliar de graça).
if [[ -f "$GGUF" ]]; then
  echo ">>> [1-2/5] $GGUF já existe — pulando merge+export"
else
  echo ">>> [1/5] merge LoRA -> $MERGED"
  MERGE_BASE="$BASE" MERGE_ADAPTER="$ADAPTER_DIR" MERGE_OUT="$MERGED" \
    uv run python merge_lora.py

  # --- 2. export GGUF q4 ---------------------------------------------------
  # export_gguf.sh faz `cd train/`, lê MERGED_DIR, escreve <NAME>-<quant>.gguf
  # aqui em train/, e remove o merged (~28 GB) ao final.
  echo ">>> [2/5] export GGUF ($QUANT_LC)"
  MERGED_DIR="$MERGED" ./export_gguf.sh --quant "$QUANT_LC" --name "$NAME"
fi

[[ -f "$GGUF" ]] || { echo "ERRO: GGUF esperado não foi gerado: $GGUF" >&2; exit 1; }

# --- 3. registrar no LM Studio --------------------------------------------
# --user-repo fixa a pasta (== NAME) -> identificador previsível "<NAME>@<quant>".
# --copy (NÃO -L): o GGUF é exportado no disco do projeto e a pasta do LM Studio
# fica em /mnt/Dados (FS diferente) → hard-link/rename dão EXDEV. Copia para lá e
# remove a fonte no projeto (reclaim). -y: sem prompts. Síncrono (já registrado).
echo ">>> [3/5] lms import -> inconfidente/$NAME ($IDENT)"
"$LMS" import "$GGUF" --user-repo "inconfidente/${NAME}" --copy -y
rm -f "$GGUF"

# --- 4. rodar o DEV --------------------------------------------------------
echo ">>> [4/5] benchmark no dev (DinFinetuned, temp 0)"
cd "$BENCH_DIR"
run_log="$(mktemp)"
# tee: mostra o progresso ao vivo E captura a saída para extrair o caminho.
uv run text-to-sql-bench run \
  --config "${EVAL_CONFIG:-config_eval_enxuto.toml}" \
  --models "$IDENT" \
  --agents DinFinetuned 2>&1 | tee "$run_log"

# Fonte da verdade do caminho: o próprio benchmark imprime "Results saved to
# results/<ts>/results.json". NÃO usar mtime de pasta — as cópias de curadoria
# perturbam o mtime e "a mais nova" pode apontar para um run antigo.
results_json="$(grep -oE 'results/[0-9_]+/results\.json' "$run_log" | tail -1)"
rm -f "$run_log"
[[ -n "$results_json" && -f "$results_json" ]] \
  || { echo "ERRO: não consegui localizar o results.json do run" >&2; exit 1; }
run_dir="$(dirname "$results_json")"

# --- 5. parse EX por nível + curadoria ------------------------------------
echo ">>> [5/5] EX por nível + curadoria"
CURATE_DIR="${RESULTS_BASE}/fase1-eval-${NAME}-$(date +%Y%m%d)"
mkdir -p "$CURATE_DIR"
cp "$results_json" "$CURATE_DIR/results.json"
cp "$run_dir/benchmark.log" "$CURATE_DIR/" 2>/dev/null || true

python3 - "$CURATE_DIR/results.json" "$IDENT" "$NAME" <<'PY' | tee "$CURATE_DIR/EX_SUMMARY.txt"
import json, sys
path, ident, name = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(path))
bm = d.get("metrics_by_model", {})
m = bm.get(ident)
if m is None:
    print(f"ERRO: modelo {ident} ausente em metrics_by_model "
          f"(chaves: {list(bm)})")
    sys.exit(1)
ex = 100 * m["execution_accuracy_score"]
em = 100 * m["exact_match_score"]
nul = 100 * m.get("null_rate", 0.0)
n = m.get("total_cases", 0)
import os
split = os.environ.get("SPLIT", "dev")
print(f"# Fase 1 — EX no {split} | checkpoint: {name} ({ident})")
print(f"# {split} N={n} | DinFinetuned | temp 0 | métrica EX corrigida")
print(f"EX global : {ex:5.1f}%   (EM {em:.1f}% | null {nul:.1f}%)")
for lvl, lm in sorted(m.get("metrics_by_level", {}).items()):
    print(f"  {lvl:8}: EX {100*lm['execution_accuracy_score']:5.1f}%  "
          f"(n={lm['total_cases']})")
PY

# --- estado limpo ----------------------------------------------------------
"$LMS" unload --all >/dev/null 2>&1 || true

echo
echo ">>> OK. Artefato curado: file://$CURATE_DIR"
