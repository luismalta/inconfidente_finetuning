"""Gera pares de preferência (DPO) ancorados em execução (EX) para a gen2.

Paradigma (ver vault: Geração 2 — Iteração 1): em vez de SFT (que decora
templates), ensinar o modelo a DISCRIMINAR SQL correto vs. SQL plausível-mas-errado,
usando o resultado da execução no Postgres como oráculo.

Para cada SourceQuestion:
  1. monta o prompt da etapa de rota (mesmo da inferência: DDL + DOMAIN_CONTEXT),
     reusando stages.expand / templates.system_for;
  2. amostra o modelo (qwen2.5-coder-14b via LM Studio) N vezes a temp alta;
  3. rotula cada candidato por EX contra o gold (check_execution_match do benchmark);
  4. forma o par: chosen = `SQL: {gold}`; rejected = `SQL: {near-miss EX-fail}`.
     Prioriza negativos "semânticos" (executam mas divergem) sobre erro de SQL.

Saída: output/preference_{train,val}.jsonl  +  output/preference_report.json
Formato de cada linha: {"system","prompt","chosen","rejected","difficulty","source_id"}
(o campo difficulty/source_id é metadado; o treino usa system/prompt/chosen/rejected).

Uso:
  uv run python scripts/build_preference_dpo.py --limit 10      # piloto
  uv run python scripts/build_preference_dpo.py                 # tudo (298)
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

# DOMAIN_CONTEXT é só uma string; check_execution_match é o comparador EX do
# benchmark. NÃO importamos do pacote `inconfidente_agent.agents` (puxa o stack
# langchain/langgraph, incompatível nesta venv) — o parser de SQL é inline abaixo.
from inconfidente_agent.external_knowledge import DOMAIN_CONTEXT
from text_to_sql_benchmark.evaluation.metrics import check_execution_match

from inconfidente_finetuning import stages
from inconfidente_finetuning.build import _load_sources
from inconfidente_finetuning.db import get_connection

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output"

LM_STUDIO_URL = "http://localhost:1234/v1/chat/completions"
# On-policy: amostra o PRÓPRIO S3 (LM Studio: "s3-enxuto"), não o coder — os
# near-misses são os erros do modelo que o ORPO vai treinar (D2 aninhado).
DEFAULT_MODEL = "s3-enxuto"
STMT_TIMEOUT_MS = 15000

# Parser de SQL — mesma lógica do DinFinetuned (din_finetuned_agent._parse_sql),
# replicada aqui para não importar o grafo do agente.
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_SQL_RE = re.compile(r"SQL:\s*(.+)", re.DOTALL | re.IGNORECASE)
_SELECT_RE = re.compile(r"\b(SELECT\b.*|WITH\b.*)", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"^```(?:sql)?\s*|\s*```$", re.IGNORECASE)


def _parse_sql(text: str) -> str:
    body = _THINK_RE.sub("", text or "").strip()
    match = _SQL_RE.search(body) or _SELECT_RE.search(body)
    sql = match.group(1).strip() if match else body
    return _FENCE_RE.sub("", sql).strip()


def _sample(model: str, system: str, user: str, temp: float) -> str:
    """Uma amostra do modelo via endpoint OpenAI-compatível do LM Studio."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temp,
        "max_tokens": 1024,
    }
    req = urllib.request.Request(
        LM_STUDIO_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"] or ""


def _label_ex(conn, gold_rows, candidate_sql: str, gold_sql: str) -> str:
    """Rotula um candidato: 'pass' | 'semantic' | 'sql_error'.

    'semantic' = executa sem erro mas o resultado diverge do gold (near-miss,
    o negativo mais valioso). 'sql_error' = não executa.
    """
    sql = (candidate_sql or "").strip().rstrip(";")
    if not sql or not sql.lower().startswith(("select", "with")):
        return "sql_error"
    try:
        rows = conn.execute_query(sql)
    except Exception:
        return "sql_error"
    return "pass" if check_execution_match(rows, gold_rows, gold_sql) else "semantic"


def _route_prompt(q, ddl_ctx: str) -> tuple[str, str, str]:
    """(system, user, chosen) da etapa de rota, via stages.expand (gold)."""
    route_stage = stages._ROUTE_BY_DIFFICULTY[q.difficulty]
    for ex in stages.expand(q, ddl_ctx, ""):
        if ex["stage"] == route_stage:
            sys_msg = ex["messages"][0]["content"]
            user = ex["messages"][1]["content"]
            return sys_msg, user, f"SQL: {q.gold_sql}"
    raise RuntimeError(f"rota não encontrada para {q.id}")


def _stratified_split(pairs: list[dict], val_frac: float = 0.1):
    """Split determinístico por dificuldade (todos os pares de uma questão
    no mesmo lado)."""
    by_q: dict[str, list[dict]] = defaultdict(list)
    for p in pairs:
        by_q[p["source_id"]].append(p)
    by_diff: dict[str, list[str]] = defaultdict(list)
    for qid, ps in by_q.items():
        by_diff[ps[0]["difficulty"]].append(qid)
    train, val = [], []
    for qids in by_diff.values():
        qids = sorted(qids)
        n_val = max(1, round(len(qids) * val_frac)) if qids else 0
        step = max(1, len(qids) // n_val) if n_val else len(qids) + 1
        placed = 0
        for i, qid in enumerate(qids):
            to_val = i % step == 0 and placed < n_val
            placed += 1 if to_val else 0
            (val if to_val else train).extend(by_q[qid])
    return train, val


def main() -> int:
    ap = argparse.ArgumentParser(prog="build-preference-dpo")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--max-rejected", type=int, default=1,
                    help="pares por questão (negativos distintos)")
    ap.add_argument("--limit", type=int, default=0, help="0 = todas")
    args = ap.parse_args()

    questions, errs = _load_sources()
    for e in errs:
        print(f"  ERRO {e}")
    # Honra o split de seleção: NÃO amostrar as questões do dev — mantém o dev
    # como conjunto de seleção limpo (sem vazamento para os pares de treino).
    dev_path = ROOT / "data" / "dev_ids.json"
    if dev_path.exists():
        dev_ids = set(json.loads(dev_path.read_text(encoding="utf-8")))
        before = len(questions)
        questions = [q for q in questions if q.id not in dev_ids]
        print(f"[dev] excluídas {before - len(questions)} do dev "
              f"→ {len(questions)} questões p/ pares")
    if args.limit:
        questions = questions[: args.limit]
    print(f"[load] {len(questions)} questões")

    # Contexto ENXUTO: só o DOMAIN_CONTEXT (sem DDL) — casa byte a byte com o
    # treino do S3 e com o inference em context_mode=enxuto (paridade T3).
    ddl_ctx = DOMAIN_CONTEXT

    conn = get_connection()
    conn.connection.autocommit = True  # candidatos read-only; erro não polui sessão
    with conn.connection.cursor() as cur:  # SET não retorna linhas → cursor cru
        cur.execute(f"SET statement_timeout = {STMT_TIMEOUT_MS}")

    pairs: list[dict] = []
    stats = Counter()
    no_pair: list[str] = []

    for i, q in enumerate(questions, 1):
        try:
            gold_rows = conn.execute_query(q.gold_sql)
        except Exception as e:
            print(f"  [skip] {q.id}: gold falhou ({e})")
            stats["gold_fail"] += 1
            continue

        system, user, chosen = _route_prompt(q, ddl_ctx)

        # amostra N candidatos e rotula
        seen_sql: set[str] = set()
        rejected_semantic: list[str] = []
        rejected_error: list[str] = []
        n_pass = 0
        for _ in range(args.samples):
            try:
                out = _sample(args.model, system, user, args.temp)
            except (urllib.error.URLError, KeyError, TimeoutError) as e:
                print(f"  [warn] {q.id}: amostra falhou ({e})")
                continue
            cand = _parse_sql(out)
            norm = " ".join(cand.split()).rstrip(";").lower()
            if not norm or norm == " ".join(q.gold_sql.split()).rstrip(";").lower():
                continue  # vazio ou idêntico ao gold
            label = _label_ex(conn, gold_rows, cand, q.gold_sql)
            if label == "pass":
                n_pass += 1
            elif norm not in seen_sql:
                seen_sql.add(norm)
                (rejected_semantic if label == "semantic"
                 else rejected_error).append(cand)

        # prioriza near-miss semântico; cai pra erro de SQL se não houver
        chosen_negs = (rejected_semantic + rejected_error)[: args.max_rejected]
        if not chosen_negs:
            no_pair.append(q.id)
            stats["no_negative"] += 1
            print(f"  [{i}/{len(questions)}] {q.id} ({q.difficulty}): "
                  f"sem negativo (pass={n_pass})")
            continue

        for neg in chosen_negs:
            pairs.append({
                "system": system,
                "prompt": user,
                "chosen": chosen,
                "rejected": f"SQL: {neg}",
                "difficulty": q.difficulty,
                "source_id": q.id,
            })
        stats[f"pairs_{q.difficulty}"] += len(chosen_negs)
        stats["semantic" if rejected_semantic else "error_only"] += 1
        print(f"  [{i}/{len(questions)}] {q.id} ({q.difficulty}): "
              f"+{len(chosen_negs)} par(es) "
              f"[sem={len(rejected_semantic)} err={len(rejected_error)} "
              f"pass={n_pass}]")

    # split + escrita
    train, val = _stratified_split(pairs)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def _write(path: Path, rows: list[dict]):
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write(OUT_DIR / "preference_train.jsonl", train)
    _write(OUT_DIR / "preference_val.jsonl", val)

    report = {
        "model": args.model,
        "samples_per_q": args.samples,
        "temp": args.temp,
        "n_questions": len(questions),
        "n_pairs": len(pairs),
        "n_train": len(train),
        "n_val": len(val),
        "pairs_by_difficulty": {
            k.replace("pairs_", ""): v
            for k, v in stats.items() if k.startswith("pairs_")
        },
        "questions_with_semantic_negative": stats["semantic"],
        "questions_only_error_negative": stats["error_only"],
        "questions_no_negative": stats["no_negative"],
        "questions_without_pair": no_pair,
    }
    (OUT_DIR / "preference_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== RESUMO ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
