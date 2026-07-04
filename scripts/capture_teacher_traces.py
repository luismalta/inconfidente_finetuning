"""Captura traços do professor (Qwen3-30B) nas 298 questões de TREINO para a
destilação (Fase 1). Roda o DinTeacherCapture (contexto full), executa o SQL
final e o gold no Postgres, e marca EX com a métrica OFICIAL do benchmark.

Saída: JSONL incremental (1 linha/questão) com trace + ex_pass. Rejection
sampling (manter só ex_pass) é feito no passo seguinte (build do dataset).

Uso:
  uv run --project ../inconfidente_benchmark python capture_teacher_traces.py \
      --out <path.jsonl> [--limit N]
"""
import argparse
import glob
import json
import os
import sys
import traceback

from dotenv import load_dotenv

BENCH = "/home/luismalta/Projects/inconfidente/inconfidente_benchmark"
SRC = "/home/luismalta/Projects/inconfidente/inconfidente-finetuning/data/source_questions"

load_dotenv(os.path.join(BENCH, ".env"))

from text_to_sql_benchmark.db.connection import BenchmarkDBConnection
from text_to_sql_benchmark.evaluation.metrics import check_execution_match
from inconfidente_agent.agents.din_teacher_capture import DinTeacherCapture


def load_sources():
    recs = []
    for f in sorted(glob.glob(os.path.join(SRC, "*.json"))):
        recs += json.load(open(f, encoding="utf-8"))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    db = BenchmarkDBConnection(
        user=os.getenv("DB_USER", "admin"),
        password=os.getenv("DB_PASSWORD", "admin"),
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", "5432"),
        database=os.getenv("DB_NAME", "transparencia"),
    )

    agent = DinTeacherCapture(
        provider="anthropic",
        model="qwen/qwen3-coder-30b",
        temperature=0.0,
        top_p=0.9,
        top_k=30,
        max_tokens=8192,
        context_mode="full",
    )

    recs = load_sources()
    if args.limit:
        recs = recs[: args.limit]

    n_pass = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for i, q in enumerate(recs, 1):
            rec = {
                "id": q["id"],
                "input": q["input"],
                "gold_sql": q["gold_sql"],
                "difficulty": q["difficulty"],
                "answer_spec": q.get("answer_spec"),
            }
            try:
                state = agent.run_workflow(q["input"])
                pred = state.get("query", "")
                rec["final_query"] = pred
                rec["question_category"] = state.get("question_category")
                rec["trace"] = state.get("trace", {})
                # EX: executa pred e gold, compara com a métrica oficial
                try:
                    gen = db.execute_query_with_columns(pred)
                except Exception as e:
                    gen = None
                    rec["pred_exec_error"] = str(e)[:300]
                gold = db.execute_query_with_columns(q["gold_sql"])
                ex = check_execution_match(
                    gen, gold, gold_sql=q["gold_sql"],
                    answer_spec=q.get("answer_spec"),
                )
                rec["ex_pass"] = bool(ex)
            except Exception as e:
                rec["ex_pass"] = False
                rec["capture_error"] = f"{e}\n{traceback.format_exc()[:500]}"
            n_pass += int(rec.get("ex_pass", False))
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(
                f"[{i}/{len(recs)}] {q['id']} ({q['difficulty']}) "
                f"ex={rec.get('ex_pass')} | acumulado pass={n_pass}",
                file=sys.stderr, flush=True,
            )

    print(f"\nFEITO: {n_pass}/{len(recs)} EX-pass -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
