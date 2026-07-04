#!/usr/bin/env bash
# Varredura de LR do S4 (ORPO aninhado), AUTÔNOMA. Grid ORPO ancorado em Hong
# 2024: {4e-6, 8e-6, 1.6e-5}. Para cada LR: gera config (sed do base), treina
# (ORPO, 1 época ~21 passos), avalia no dev com eval_checkpoint.sh --base
# <S3-merged> (context enxuto), e segue mesmo se algo falhar. No fim, tabula o EX
# de todos os S4 + o S3 (baseline do H3).
set -uo pipefail
cd "$(dirname "$0")"
export AXOLOTL_DO_NOT_TRACK=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LMS="${LMS:-$HOME/.lmstudio/bin/lms}"
BASE_CFG="qwen3-14b-s4-orpo.yml"
S3_MERGED="./outputs/s3-merged-base"
DATE="$(date +%Y%m%d)"
RES_BASE="$HOME/Documents/Resultados"
SWEEP_DIR="$RES_BASE/fase1-s4-lr-sweep-$DATE"
mkdir -p "$SWEEP_DIR"
LOG="$SWEEP_DIR/sweep.log"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

NAMES=(s4-lr4e-6 s4-lr8e-6 s4-lr1.6e-5)
declare -A LR=( [s4-lr4e-6]=0.000004 [s4-lr8e-6]=0.000008 [s4-lr1.6e-5]=0.000016 )

log "INÍCIO varredura ORPO: ${NAMES[*]}"

for name in "${NAMES[@]}"; do
  lr="${LR[$name]}"
  log ">>> $name (lr=$lr) — config"
  cfg="_sweep_${name}.yml"
  sed -e "s/^learning_rate:.*/learning_rate: ${lr}/" \
      -e "s#^output_dir:.*#output_dir: ./outputs/${name}#" \
      "$BASE_CFG" > "$cfg"

  "$LMS" unload --all >/dev/null 2>&1 || true

  log ">>> $name — treino ORPO"
  if ! uv run axolotl train "$cfg" > "$SWEEP_DIR/train_${name}.log" 2>&1; then
    log "  !! FALHOU treino $name (ver train_${name}.log) — pulando"; continue
  fi

  log ">>> $name — eval (base=S3-merged, context enxuto)"
  if ! ./eval_checkpoint.sh "outputs/${name}" --name "${name}" \
        --base "$S3_MERGED" > "$SWEEP_DIR/eval_${name}.log" 2>&1; then
    log "  !! FALHOU eval $name (ver eval_${name}.log) — pulando"; continue
  fi
  log "  OK $name"
done

log ">>> Tabulando EX (S4 por LR + S3 baseline p/ H3)"
python3 - "$RES_BASE" <<'PY' | tee -a "$LOG"
import glob, json, os, sys
res_base = sys.argv[1]
label = {"s3-enxuto": "S3 (baseline)", "s4-lr4e-6": "S4 4e-6",
         "s4-lr8e-6": "S4 8e-6", "s4-lr1.6e-5": "S4 1.6e-5"}
rows = []
for d in glob.glob(os.path.join(res_base, "fase1-eval-s3-enxuto*")) + \
         glob.glob(os.path.join(res_base, "fase1-eval-s4*")):
    rj = os.path.join(d, "results.json")
    if not os.path.exists(rj):
        continue
    m = json.load(open(rj)).get("metrics_by_model", {})
    if not m:
        continue
    key = next(iter(m)); mm = m[key]; lvl = mm.get("metrics_by_level", {})
    ex = lambda L: 100*lvl[L]["execution_accuracy_score"] if L in lvl else None
    rows.append(dict(lr=label.get(key, key), exv=100*mm["execution_accuracy_score"],
        easy=ex("Easy"), med=ex("Medium"), hard=ex("Hard"),
        em=100*mm["exact_match_score"], null=100*mm.get("null_rate", 0)))
order = {"S3 (baseline)": 0, "S4 4e-6": 1, "S4 8e-6": 2, "S4 1.6e-5": 3}
rows.sort(key=lambda r: order.get(r["lr"], 9))
print("\n=== H3: S4 (ORPO) vs S3 — EX no dev (50, temp 0, enxuto) ===")
print(f"{'arm/LR':16}{'EX':>7}{'Easy':>7}{'Med':>7}{'Hard':>7}{'EM':>7}{'null':>7}")
f = lambda x: f"{x:6.1f}" if x is not None else "   -  "
for r in rows:
    print(f"{r['lr']:16}{f(r['exv'])}{f(r['easy'])}{f(r['med'])}{f(r['hard'])}{f(r['em'])}{f(r['null'])}")
s4 = [r for r in rows if r["lr"].startswith("S4")]
s3 = next((r for r in rows if "baseline" in r["lr"]), None)
if s4 and s3:
    best = max(s4, key=lambda r: r["exv"])
    d = best["exv"] - s3["exv"]
    print(f"\nMelhor S4: {best['lr']} (EX {best['exv']:.1f}%) | S3 = {s3['exv']:.1f}% "
          f"| Δ(S4-S3) = {d:+.1f}pp")
PY
log "FIM. Resumo em $SWEEP_DIR"
