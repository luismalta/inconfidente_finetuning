"""Monta o dataset SFT DESTILADO a partir dos traços do professor (Qwen3-30B).

Rejection sampling: usa só questões com ``ex_pass=True``. Reformata o CoT real
do professor no MESMO molde do build templado (`<think>{reasoning}</think>\n\n
{marcador}: {saída}`), com contexto FULL (DDL+domínio) — então a ÚNICA diferença
vs o dataset do S3-full é o conteúdo do raciocínio (autêntico vs templado).

Estágios por questão (como ocorreram no professor): schema_linking,
question_classification, <route>, self_correction, [error_correction se houve].

Uso:
  uv run python build_distill_dataset.py --traces <in.jsonl> --out-dir <dir> \
      [--val-frac 0.17]
"""
import argparse
import json
import os
import random
import re

from inconfidente_finetuning.schema_info import get_ddl, has_cache, refresh_ddl
from inconfidente_finetuning.templates import system_for
from inconfidente_agent.external_knowledge import DOMAIN_CONTEXT

_ROUTE_STAGES = {"easy_route", "non_nested_route", "nested_route"}


def _think(body: str) -> str:
    return f"<think>\n{body.strip()}\n</think>"


def _assistant(think_body: str, output: str) -> str:
    return f"{_think(think_body)}\n\n{output}"


def _split_schema_linking(text: str):
    """Separa o CoT do professor em (rationale, 'Schema_links: [...]', bracket)."""
    m = re.search(r"Schema_links:\s*(\[.*?\])", text, re.S)
    if not m:
        # sem marcador explícito: usa o texto todo como rationale e bracket vazio
        return text.strip(), "Schema_links: []", "[]"
    bracket = m.group(1)
    rationale = text[: m.start()].strip()
    return rationale, f"Schema_links: {bracket}", bracket


def _ex(stage, source_id, difficulty, system, user, assistant):
    return {
        "stage": stage,
        "source_id": source_id,
        "difficulty": difficulty,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }


def expand_trace(rec: dict, ctx: str) -> list[dict]:
    """Traço EX-pass -> exemplos por estágio, formato idêntico ao build templado."""
    t = rec.get("trace") or {}
    qid, q, diff = rec["id"], rec["input"], rec["difficulty"]
    out = []

    # 1) schema_linking
    sl = t.get("schema_linking")
    if not sl:
        return []  # sem schema_linking não há traço utilizável
    rationale, links_out, bracket = _split_schema_linking(sl)
    out.append(_ex(
        "schema_linking", qid, diff, system_for("schema_linking", ctx),
        f"Q: {q} A:", _assistant(rationale, links_out),
    ))

    # 2) question_classification
    qc = t.get("question_classification")
    if qc:
        label = qc["label"]
        out.append(_ex(
            "question_classification", qid, diff,
            system_for("question_classification", ctx),
            f"Q: {q} Schema Linking: {bracket} A:",
            _assistant(qc["reasoning"], f'Label: "{label}"'),
        ))

    # 3) rota (a que o professor de fato usou)
    route = next((s for s in _ROUTE_STAGES if s in t), None)
    if route:
        r = t[route]
        if route == "easy_route":
            user = f"Q: {q} Schema_links: {bracket} SQL:"
        else:
            user = f"Q: {q} Schema Links: {bracket} A:"
        out.append(_ex(
            route, qid, diff, system_for(route, ctx),
            user, _assistant(r["reasoning"], f"SQL: {r['sql']}"),
        ))

    # 4) self_correction — sistema com {input}/{sql} (= SQL pré-correção da rota)
    sc = t.get("self_correction")
    if sc and route:
        pre_sql = t[route]["sql"]
        sc_system = (
            system_for("self_correction", ctx)
            .replace("{input}", q)
            .replace("{sql}", pre_sql)
        )
        out.append(_ex(
            "self_correction", qid, diff, sc_system,
            "Review and correct the SQL above if necessary.",
            _assistant(sc["reasoning"], f"Fixed SQL QUERY: {sc['sql']}"),
        ))

    # 5) error_correction — só se o professor de fato corrigiu erro
    ecs = t.get("error_correction") or []
    prev_sql = sc["sql"] if sc else (t[route]["sql"] if route else "")
    for ec in ecs:
        ec_user = (
            f"The original SQL query was: {prev_sql}\n"
            f"The error message returned was: <erro do Postgres>\n"
            "Based on this, correct the SQL query."
        )
        out.append(_ex(
            "error_correction", qid, diff,
            system_for("error_correction", ctx), ec_user,
            _assistant(ec["reasoning"], ec["sql"]),
        ))
        prev_sql = ec["sql"]

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--val-frac", type=float, default=0.17)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ddl = get_ddl() if has_cache() else refresh_ddl()
    ctx = ddl + "\n" + DOMAIN_CONTEXT  # full, igual ao agente/S3-full

    recs = [json.loads(l) for l in open(args.traces, encoding="utf-8")]
    passed = [r for r in recs if r.get("ex_pass")]
    print(f"[rejection] {len(passed)}/{len(recs)} EX-pass mantidas")

    # split por QUESTÃO (não por exemplo) p/ não vazar estágios da mesma questão
    random.Random(args.seed).shuffle(passed)
    n_val = max(1, int(len(passed) * args.val_frac))
    val_q, train_q = passed[:n_val], passed[n_val:]

    def build(qs):
        exs = []
        for r in qs:
            exs += expand_trace(r, ctx)
        return exs

    train, val = build(train_q), build(val_q)
    os.makedirs(args.out_dir, exist_ok=True)
    for name, exs in (("train", train), ("val", val)):
        path = os.path.join(args.out_dir, f"{name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for e in exs:
                f.write(json.dumps({"messages": e["messages"]},
                                   ensure_ascii=False) + "\n")
    print(f"[done] train={len(train)} ({len(train_q)} q) "
          f"val={len(val)} ({len(val_q)} q) -> {args.out_dir}")
    from collections import Counter
    print("[stages train]", dict(Counter(e["stage"] for e in train)))


if __name__ == "__main__":
    main()
