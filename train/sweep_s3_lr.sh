#!/usr/bin/env bash
# Varredura de LR do S3 enxuto (Fase 1, §7.1), AUTÔNOMA (roda desatendida).
# Para cada LR: gera config (sed do base), treina via axolotl, avalia no dev com
# eval_checkpoint.sh, e segue para o próximo MESMO se algo falhar. No fim, tabula
# o EX de todos (incluindo o 1e-4 já avaliado). NÃO usa run_training.sh (cujo
# merge tem path hardcoded errado); o merge correto é feito pelo eval_checkpoint.
#
# LRs: {5e-6, 1e-5, 5e-5}. O 1e-4 (âncora) já foi treinado/avaliado (EX 52%) e
# entra só na tabela final.
#
# Uso: nohup ./sweep_s3_lr.sh & (ou run_in_background). ~3h por LR (~9h total).
set -uo pipefail                       # SEM -e: continuar no próximo LR em falha
cd "$(dirname "$0")"                   # train/
export AXOLOTL_DO_NOT_TRACK=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LMS="${LMS:-$HOME/.lmstudio/bin/lms}"
BASE_CFG="qwen3-14b-s3-enxuto.yml"
DATE="$(date +%Y%m%d)"
RES_BASE="$HOME/Documents/Resultados"
SWEEP_DIR="$RES_BASE/fase1-s3-lr-sweep-$DATE"
mkdir -p "$SWEEP_DIR"
LOG="$SWEEP_DIR/sweep.log"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

# nome -> learning_rate (decimais explícitos: YAML não trata "5e-6" como float)
NAMES=(s3-lr5e-6 s3-lr1e-5 s3-lr5e-5)
declare -A LR=( [s3-lr5e-6]=0.000005 [s3-lr1e-5]=0.00001 [s3-lr5e-5]=0.00005 )

log "INÍCIO da varredura: ${NAMES[*]} (1e-4 já avaliado = 52%)"

for name in "${NAMES[@]}"; do
  lr="${LR[$name]}"
  log ">>> $name (lr=$lr) — gerando config"
  cfg="_sweep_${name}.yml"
  sed -e "s/^learning_rate:.*/learning_rate: ${lr}/" \
      -e "s#^output_dir:.*#output_dir: ./outputs/${name}#" \
      "$BASE_CFG" > "$cfg"

  "$LMS" unload --all >/dev/null 2>&1 || true

  log ">>> $name — treino (axolotl)"
  if ! uv run axolotl train "$cfg" > "$SWEEP_DIR/train_${name}.log" 2>&1; then
    log "  !! FALHOU treino de $name (ver train_${name}.log) — pulando"
    continue
  fi

  log ">>> $name — eval (eval_checkpoint.sh)"
  if ! ./eval_checkpoint.sh "outputs/${name}" --name "${name}" \
        > "$SWEEP_DIR/eval_${name}.log" 2>&1; then
    log "  !! FALHOU eval de $name (ver eval_${name}.log) — pulando"
    continue
  fi
  log "  OK $name concluído"
done

# --- tabela final: parseia os results.json curados (sweep + o 1e-4) -----------
log ">>> Tabulando EX de todos os LRs"
python3 - "$RES_BASE" "$DATE" <<'PY' | tee -a "$LOG"
import glob, json, os, sys
res_base, date = sys.argv[1], sys.argv[2]
# Sem pinar a data: evals que cruzam a meia-noite curam em pasta de outro dia.
dirs = sorted(glob.glob(os.path.join(res_base, "fase1-eval-s3*")))
label = {"s3-enxuto": "1e-4 (âncora)", "s3-lr5e-6": "5e-6",
         "s3-lr1e-5": "1e-5", "s3-lr5e-5": "5e-5"}
rows = []
for d in dirs:
    rj = os.path.join(d, "results.json")
    if not os.path.exists(rj):
        continue
    m = json.load(open(rj)).get("metrics_by_model", {})
    if not m:
        continue
    key = next(iter(m))
    mm = m[key]
    lvl = mm.get("metrics_by_level", {})
    def ex(L): return 100*lvl.get(L, {}).get("execution_accuracy_score", 0) if L in lvl else None
    rows.append({
        "lr": label.get(key, key),
        "ex": 100*mm["execution_accuracy_score"],
        "easy": ex("Easy"), "med": ex("Medium"), "hard": ex("Hard"),
        "null": 100*mm.get("null_rate", 0),
    })
rows.sort(key=lambda r: -r["ex"])
print("\n=== VARREDURA DE LR — S3 enxuto (dev=50, DinFinetuned, temp 0) ===")
print(f"{'LR':14}{'EX':>7}{'Easy':>7}{'Med':>7}{'Hard':>7}{'null':>7}")
for r in rows:
    def f(x): return f"{x:6.1f}" if x is not None else "   -  "
    print(f"{r['lr']:14}{f(r['ex'])}{f(r['easy'])}{f(r['med'])}{f(r['hard'])}{f(r['null'])}")
best = rows[0] if rows else None
print(f"\nMELHOR LR por EX no dev: {best['lr']} (EX {best['ex']:.1f}%)" if best else "sem resultados")
PY

log "FIM da varredura. Resumo em $SWEEP_DIR"
