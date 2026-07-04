"""Orquestra a geração do dataset.

Fluxo: load → validação Pydantic → holdout → gates estáticos →
verificação por execução (opcional) → expansão por etapa → dedup →
split estratificado → escreve train/val JSONL + report.json + MANIFEST.
"""

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path

from pydantic import ValidationError

from inconfidente_finetuning import chat_format, holdout, stages, verify
from inconfidente_finetuning.schema import SourceQuestion
from inconfidente_finetuning.schema_info import get_ddl, has_cache, refresh_ddl

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "data" / "source_questions"
OUT_DIR = ROOT / "output"
MANIFEST = ROOT / "data" / "MANIFEST.json"

TARGET_MIN = 300
TARGET_MAX = 600

# Limites de distribuição de filtros (anti-overfit). Aprendido na iteração 1:
# o modelo decorou municipio/exercicio porque o treino tinha 85%/100%. O
# benchmark (alvo) tem ~14%/48% e 51% sem nenhum dos dois.
DIST_LIMITS = {
    "pct_municipio_max": 0.45,
    "pct_exercicio_max": 0.70,
    "pct_sem_filtro_min": 0.25,
    "cidade_max_share_max": 0.15,
}


def _filter_distribution(
    accepted: list[SourceQuestion],
) -> tuple[dict, list[str]]:
    """Distribuição de filtros sobre os gold_sql + violações dos limites."""
    n = len(accepted) or 1
    n_mun = n_ex = n_none = 0
    cities: Counter = Counter()
    cols: Counter = Counter()
    for q in accepted:
        f = verify.gold_filter_flags(q.gold_sql)
        n_mun += f["municipio"]
        n_ex += f["exercicio"]
        if not f["municipio"] and not f["exercicio"]:
            n_none += 1
        cities.update(f["cities"])
        cols.update(f["filter_cols"])
    top_city, top_n = (cities.most_common(1) or [("", 0)])[0]
    dist = {
        "pct_municipio": round(n_mun / n, 3),
        "pct_exercicio": round(n_ex / n, 3),
        "pct_sem_filtro": round(n_none / n, 3),
        "cidade_max_share": round(top_n / n, 3),
        "cidade_mais_frequente": top_city,
        "cidades_distintas": len(cities),
        "colunas_de_filtro": dict(cols.most_common(20)),
    }
    viol: list[str] = []
    if dist["pct_municipio"] > DIST_LIMITS["pct_municipio_max"]:
        viol.append(
            f"pct_municipio={dist['pct_municipio']:.0%} > "
            f"{DIST_LIMITS['pct_municipio_max']:.0%}"
        )
    if dist["pct_exercicio"] > DIST_LIMITS["pct_exercicio_max"]:
        viol.append(
            f"pct_exercicio={dist['pct_exercicio']:.0%} > "
            f"{DIST_LIMITS['pct_exercicio_max']:.0%}"
        )
    if dist["pct_sem_filtro"] < DIST_LIMITS["pct_sem_filtro_min"]:
        viol.append(
            f"pct_sem_filtro={dist['pct_sem_filtro']:.0%} < "
            f"{DIST_LIMITS['pct_sem_filtro_min']:.0%}"
        )
    if dist["cidade_max_share"] > DIST_LIMITS["cidade_max_share_max"]:
        viol.append(
            f"cidade_max_share={dist['cidade_max_share']:.0%} "
            f"({top_city}) > {DIST_LIMITS['cidade_max_share_max']:.0%}"
        )
    return dist, viol


def _load_sources() -> tuple[list[SourceQuestion], list[str]]:
    """Carrega e valida todos os shards. Retorna (questões, erros)."""
    questions: list[SourceQuestion] = []
    errors: list[str] = []
    seen_ids: set[str] = set()
    files = sorted(SRC_DIR.glob("*.json"))
    for path in files:
        try:
            records = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            errors.append(f"{path.name}: JSON inválido: {e}")
            continue
        for rec in records:
            try:
                q = SourceQuestion(**rec)
            except ValidationError as e:
                errors.append(f"{path.name}/{rec.get('id', '?')}: {e}")
                continue
            if q.id in seen_ids:
                errors.append(f"{path.name}: id duplicado {q.id}")
                continue
            seen_ids.add(q.id)
            questions.append(q)
    return questions, errors


def _stratified_split(
    by_source: dict[str, list[dict]],
    questions: list[SourceQuestion],
    val_frac: float = 0.1,
    dev_ids: set[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Split por questão (todos os exemplos juntos). Se ``dev_ids`` for dado,
    val = questões nesse manifesto (autoritativo, casa com o dev de seleção da
    Fase 0); senão, estratificado por difficulty (determinístico)."""
    train: list[dict] = []
    val: list[dict] = []
    if dev_ids is not None:
        for q in questions:
            (val if q.id in dev_ids else train).extend(by_source[q.id])
        return train, val
    by_diff: dict[str, list[SourceQuestion]] = defaultdict(list)
    for q in questions:
        by_diff[q.difficulty].append(q)
    for qs in by_diff.values():
        qs_sorted = sorted(qs, key=lambda q: q.id)
        n_val = max(1, round(len(qs_sorted) * val_frac)) if qs_sorted else 0
        # espalha as amostras de val de forma determinística (1 a cada `step`)
        step = max(1, len(qs_sorted) // n_val) if n_val else len(qs_sorted) + 1
        placed_val = 0
        for i, q in enumerate(qs_sorted):
            to_val = i % step == 0 and placed_val < n_val
            if to_val:
                placed_val += 1
            (val if to_val else train).extend(by_source[q.id])
    return train, val


def _dedup(examples: list[dict]) -> tuple[list[dict], int]:
    seen: set[tuple[str, str]] = set()
    out: list[dict] = []
    removed = 0
    for ex in examples:
        key = (
            ex["messages"][1]["content"].strip(),
            ex["messages"][2]["content"].strip(),
        )
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        out.append(ex)
    return out, removed


def _write_jsonl(path: Path, examples: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps({"messages": ex["messages"]},
                               ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(prog="build-dataset")
    ap.add_argument(
        "--no-verify",
        action="store_true",
        help="pula os gates de execução (banco fora do ar)",
    )
    ap.add_argument(
        "--refresh-ddl",
        action="store_true",
        help="reintrospecta a DDL do banco e atualiza o cache",
    )
    ap.add_argument(
        "--no-chat-check",
        action="store_true",
        help="pula a validação via apply_chat_template do qwen3",
    )
    ap.add_argument(
        "--strict-dist",
        action="store_true",
        help="falha o build se a distribuição de filtros violar os limites "
        "(anti-overfit); por padrão só avisa",
    )
    ap.add_argument(
        "--context",
        choices=("full", "ddl_only", "enxuto"),
        default="full",
        help="contexto injetado em {schemas_info}, espelhando os context_mode "
        "do agente (paridade T3): 'full' = DDL + DOMAIN_CONTEXT (casa com "
        "context_mode=full, o S2full); 'ddl_only' = só DDL (era o 'full' antigo "
        "da Fase 0); 'enxuto' = só DOMAIN_CONTEXT (arms de FT enxutos da Fase 1)",
    )
    args = ap.parse_args()

    # os broken_sql falham de propósito; não poluir a saída com esses erros
    logging.getLogger(
        "inconfidente_agent.db_connections.postgres"
    ).setLevel(logging.CRITICAL)

    questions, load_errors = _load_sources()
    print(f"[load] {len(questions)} questões-fonte; "
          f"{len(load_errors)} erro(s) de validação")
    for e in load_errors:
        print(f"  ERRO {e}")
    if not questions:
        print("Nenhuma questão válida. Abortando.")
        return 1

    # held-out
    ho = holdout.holdout_problems(questions)
    for p in ho:
        print(f"  HELD-OUT {p}")

    # DDL
    if args.refresh_ddl or not has_cache():
        if args.no_verify and not has_cache():
            print("[ddl] sem cache e --no-verify: usando DDL placeholder")
            ddl = "-- DDL indisponível (gere com o banco no ar) --"
        else:
            print("[ddl] introspectando o banco…")
            ddl = refresh_ddl()
    else:
        ddl = get_ddl()

    # contexto injetado em {schemas_info}, espelhando o agente (paridade T3):
    #   enxuto   = DOMAIN_CONTEXT          (context_mode=enxuto)
    #   ddl_only = DDL                     (context_mode=ddl_only; era o 'full' antigo)
    #   full     = DDL + "\n" + DOMAIN_CONTEXT  (context_mode=full = S2full)
    if args.context == "enxuto":
        from inconfidente_agent.external_knowledge import DOMAIN_CONTEXT

        ctx = DOMAIN_CONTEXT
    elif args.context == "ddl_only":
        ctx = ddl
    else:  # full — mesma composição do din_agent.schema_linking (full)
        from inconfidente_agent.external_knowledge import DOMAIN_CONTEXT

        ctx = ddl + "\n" + DOMAIN_CONTEXT
    print(f"[context] modo={args.context} ({len(ctx)} chars)")

    # verificação por execução
    conn = None
    if not args.no_verify:
        from inconfidente_finetuning.db import get_connection

        conn = get_connection()
        if conn.connection is None:
            print("[verify] banco inacessível. Use --no-verify ou suba o DB.")
            return 1

    rejected: list[str] = []
    pg_errors: dict[str, str] = {}
    verified_ids: set[str] = set()
    accepted: list[SourceQuestion] = []

    for q in questions:
        problems = verify.static_gates(q)
        if not args.no_verify:
            ok, n, err = verify.verify_gold(conn, q.gold_sql)
            if not ok:
                problems.append(f"gold_sql falhou: {err}")
            failed, msg = verify.capture_error(
                conn, q.reasoning.error_correction.broken_sql
            )
            if not failed:
                problems.append("broken_sql não falhou (esperado erro)")
            else:
                pg_errors[q.id] = msg
            if ok and failed:
                verified_ids.add(q.id)
        if problems:
            rejected.append(f"{q.id}: " + "; ".join(problems))
            continue
        accepted.append(q)

    for r in rejected:
        print(f"  REJEITADO {r}")
    print(f"[gates] {len(accepted)} aceitas, {len(rejected)} rejeitadas")

    if ho:
        print("Contaminação held-out detectada. Abortando.")
        return 1

    # expansão
    by_source: dict[str, list[dict]] = {}
    all_examples: list[dict] = []
    for q in accepted:
        exs = stages.expand(q, ctx, pg_errors.get(q.id, ""))
        by_source[q.id] = exs
        all_examples.extend(exs)

    # validação estrutural do chat
    struct_problems: list[str] = []
    for ex in all_examples:
        struct_problems.extend(chat_format.validate_structure(ex))
    for p in struct_problems[:20]:
        print(f"  ESTRUTURA {p}")

    # dedup
    all_examples, removed = _dedup(all_examples)

    # distribuição de filtros (anti-overfit)
    dist, dist_viol = _filter_distribution(accepted)
    print(
        f"[dist] municipio={dist['pct_municipio']:.0%} "
        f"exercicio={dist['pct_exercicio']:.0%} "
        f"sem_filtro={dist['pct_sem_filtro']:.0%} "
        f"cidade_max={dist['cidade_max_share']:.0%} "
        f"({dist['cidades_distintas']} cidades)"
    )
    for v in dist_viol:
        print(f"  DISTRIBUIÇÃO {v}")

    # split
    _dev_path = ROOT / "data" / "dev_ids.json"
    _dev_ids = (
        set(json.loads(_dev_path.read_text(encoding="utf-8")))
        if _dev_path.exists() else None
    )
    train, val = _stratified_split(by_source, accepted, dev_ids=_dev_ids)

    _write_jsonl(OUT_DIR / "train.jsonl", train)
    _write_jsonl(OUT_DIR / "val.jsonl", val)

    # chat template check
    chat_report = {"status": "skipped", "reason": "--no-chat-check"}
    if not args.no_chat_check:
        chat_report = chat_format.try_apply_chat_template(train + val)

    # relatórios
    report = {
        "source_questions": len(questions),
        "accepted": len(accepted),
        "rejected": len(rejected),
        "rejected_detail": rejected,
        "verified": len(verified_ids),
        "verify_mode": "off" if args.no_verify else "on",
        "examples_total": len(all_examples),
        "dedup_removed": removed,
        "train": len(train),
        "val": len(val),
        "by_stage": dict(Counter(e["stage"] for e in all_examples)),
        "by_difficulty": dict(
            Counter(q.difficulty for q in accepted)
        ),
        "by_persona": dict(Counter(q.persona for q in accepted)),
        "by_phrasing": dict(
            Counter(q.phrasing_style for q in accepted)
        ),
        "sql_features": dict(
            Counter(f for q in accepted for f in q.sql_features)
        ),
        "tables": dict(
            Counter(t for q in accepted for t in q.tables)
        ),
        "filter_distribution": dist,
        "filter_distribution_violations": dist_viol,
        "holdout_problems": ho,
        "structure_problems": struct_problems,
        "chat_template": chat_report,
        "target": {"min": TARGET_MIN, "max": TARGET_MAX,
                   "progress": len(accepted)},
    }
    (OUT_DIR / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    MANIFEST.write_text(
        json.dumps(
            {
                "accepted": len(accepted),
                "by_difficulty": report["by_difficulty"],
                "by_persona": report["by_persona"],
                "sql_features": report["sql_features"],
                "tables": report["tables"],
                "target": report["target"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"[done] train={len(train)} val={len(val)} "
          f"(dedup removeu {removed}); report em output/report.json")
    if dist_viol and args.strict_dist:
        print("Distribuição de filtros fora dos limites (--strict-dist). "
              "Abortando.")
        return 1
    if len(accepted) < TARGET_MIN:
        print(f"[progresso] {len(accepted)}/{TARGET_MIN}+ questões — "
              "continue autorando lotes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
