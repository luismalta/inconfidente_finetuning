"""Gera um segundo dataset como subamostra estratificada do dataset 1.

Seleciona ``N`` exemplos (linhas literais de ``output/*.jsonl``) preservando as
proporções do dataset original por estrato ``(stage, difficulty)`` e conferindo
as marginais secundárias (persona, phrasing, sql_features, tabelas).

Não autora nada novo nem altera o dataset 1: apenas escolhe um subconjunto das
linhas já geradas e verificadas. Determinístico (sem aleatoriedade).

Uso:
    uv run subsample-dataset --n 300 --out-dir output_v2
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from inconfidente_finetuning.build import _load_sources, _stratified_split
from inconfidente_finetuning.schema import SourceQuestion
from inconfidente_finetuning.schema_info import get_ddl
from inconfidente_finetuning.stages import expand

ROOT = Path(__file__).resolve().parents[2]
OUT1_DIR = ROOT / "output"


def _meta_index(
    questions: list[SourceQuestion], ddl: str
) -> tuple[dict[str, dict], dict[tuple[str, str], dict]]:
    """Re-expande as fontes p/ recuperar metadados por exemplo.

    Retorna dois índices p/ casar com as linhas de ``output/``:
    - por ``assistant`` (robusto ao texto do erro pg, que só aparece no
      ``user`` de error_correction);
    - por ``(user, assistant)`` (desambigua colisões raras).
    O ``assistant`` nunca contém a mensagem de erro do Postgres, então casa
    igual entre a re-expansão offline e os arquivos já escritos.
    """
    by_assistant: dict[str, dict] = {}
    by_pair: dict[tuple[str, str], dict] = {}
    src_by_id = {q.id: q for q in questions}
    for q in questions:
        for ex in expand(q, ddl, pg_error=""):
            src = src_by_id[ex["source_id"]]
            meta = {
                "stage": ex["stage"],
                "difficulty": ex["difficulty"],
                "source_id": ex["source_id"],
                "persona": src.persona,
                "phrasing_style": src.phrasing_style,
            }
            asst = ex["messages"][2]["content"].strip()
            user = ex["messages"][1]["content"].strip()
            by_assistant.setdefault(asst, meta)
            by_pair[(user, asst)] = meta
    return by_assistant, by_pair


def _load_output_lines(path: Path) -> list[dict]:
    lines: list[dict] = []
    if not path.exists():
        return lines
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if raw:
            lines.append(json.loads(raw))
    return lines


def _attach_meta(
    lines: list[dict],
    by_assistant: dict[str, dict],
    by_pair: dict[tuple[str, str], dict],
) -> tuple[list[dict], int]:
    """Anexa metadados a cada linha de saída. Retorna (linhas, n_sem_match)."""
    out: list[dict] = []
    unmatched = 0
    for ln in lines:
        msgs = ln["messages"]
        user = msgs[1]["content"].strip()
        asst = msgs[2]["content"].strip()
        meta = by_pair.get((user, asst)) or by_assistant.get(asst)
        if meta is None:
            unmatched += 1
            continue
        out.append({**meta, "messages": msgs})
    return out, unmatched


def _allocate(strata_sizes: dict, n: int) -> dict:
    """Aloca ``n`` proporcionalmente aos tamanhos dos estratos (soma == n)."""
    total = sum(strata_sizes.values())
    raw = {k: n * v / total for k, v in strata_sizes.items()}
    alloc = {k: int(v) for k, v in raw.items()}
    short = n - sum(alloc.values())
    # distribui o resto pelas maiores partes fracionárias (desempate por chave)
    frac = sorted(
        raw,
        key=lambda k: (raw[k] - alloc[k], strata_sizes[k], k),
        reverse=True,
    )
    for k in frac[:short]:
        alloc[k] += 1
    return alloc


def _pick_even(items: list[dict], k: int) -> list[dict]:
    """Escolhe ``k`` de ``items`` espaçados uniformemente (determinístico)."""
    if k <= 0:
        return []
    if k >= len(items):
        return list(items)
    step = len(items) / k
    return [items[int(i * step)] for i in range(k)]


# eixos de estratificação: garante que stage/difficulty/persona/phrasing
# mantenham as proporções do dataset 1 na subamostra.
_STRATA_KEYS = ("stage", "difficulty", "persona", "phrasing_style")


def subsample(examples: list[dict], n: int) -> list[dict]:
    """Subamostra estratificada (determinística) preservando as proporções
    de stage × difficulty × persona × phrasing via alocação por maior resto."""
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for i, ex in enumerate(examples):
        strata[tuple(ex[k] for k in _STRATA_KEYS)].append((i, ex))
    sizes = {k: len(v) for k, v in strata.items()}
    alloc = _allocate(sizes, n)
    chosen: list[dict] = []
    for key, items in strata.items():
        ordered = [
            ex
            for _, ex in sorted(items, key=lambda t: (t[1]["source_id"], t[0]))
        ]
        chosen.extend(_pick_even(ordered, alloc[key]))
    return chosen


def _build_report(
    selected: list[dict],
    questions: list[SourceQuestion],
    source_total: int,
    n: int,
) -> dict:
    src_by_id = {q.id: q for q in questions}
    sampled_sources = {ex["source_id"] for ex in selected}
    sampled_q = [src_by_id[i] for i in sampled_sources if i in src_by_id]
    return {
        "sampled_from": "output/",
        "requested_n": n,
        "examples_total": len(selected),
        "source_examples_total": source_total,
        "sample_fraction": round(len(selected) / source_total, 4)
        if source_total
        else 0,
        "distinct_sources": len(sampled_sources),
        "by_stage": dict(Counter(e["stage"] for e in selected)),
        "by_difficulty": dict(Counter(e["difficulty"] for e in selected)),
        "by_persona": dict(Counter(e["persona"] for e in selected)),
        "by_phrasing": dict(Counter(e["phrasing_style"] for e in selected)),
        # features/tabelas: por questão-fonte distinta representada na amostra
        "sql_features": dict(
            Counter(f for q in sampled_q for f in q.sql_features)
        ),
        "tables": dict(Counter(t for q in sampled_q for t in q.tables)),
    }


def _write_jsonl(path: Path, examples: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(
                json.dumps({"messages": ex["messages"]}, ensure_ascii=False)
                + "\n"
            )


def main() -> int:
    ap = argparse.ArgumentParser(prog="subsample-dataset")
    ap.add_argument("--n", type=int, default=300, help="nº de exemplos")
    ap.add_argument("--out-dir", default="output_v2")
    ap.add_argument("--val-frac", type=float, default=0.1)
    args = ap.parse_args()

    out_dir = (ROOT / args.out_dir).resolve()

    questions, load_errors = _load_sources()
    for e in load_errors:
        print(f"  ERRO {e}")
    if not questions:
        print("Nenhuma questão-fonte válida. Abortando.")
        return 1

    ddl = get_ddl()
    by_assistant, by_pair = _meta_index(questions, ddl)

    lines = _load_output_lines(OUT1_DIR / "train.jsonl") + _load_output_lines(
        OUT1_DIR / "val.jsonl"
    )
    if not lines:
        print("output/ vazio. Rode o build do dataset 1 primeiro.")
        return 1

    tagged, unmatched = _attach_meta(lines, by_assistant, by_pair)
    print(
        f"[load] {len(lines)} linhas do dataset 1; "
        f"{len(tagged)} com metadados; {unmatched} sem match"
    )
    if unmatched:
        print(f"  AVISO: {unmatched} linha(s) sem metadados (ignoradas)")

    if args.n > len(tagged):
        print(f"--n={args.n} > {len(tagged)} disponíveis. Abortando.")
        return 1

    selected = subsample(tagged, args.n)
    print(f"[sample] {len(selected)} exemplos selecionados")

    # split train/val reusando a lógica determinística do build
    by_source: dict[str, list[dict]] = defaultdict(list)
    for ex in selected:
        by_source[ex["source_id"]].append(ex)
    sel_sources = [q for q in questions if q.id in by_source]
    train, val = _stratified_split(by_source, sel_sources, args.val_frac)

    _write_jsonl(out_dir / "train.jsonl", train)
    _write_jsonl(out_dir / "val.jsonl", val)

    report = _build_report(selected, questions, len(lines), args.n)
    report["train"] = len(train)
    report["val"] = len(val)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"[done] train={len(train)} val={len(val)} "
        f"-> {out_dir}; report em {out_dir / 'report.json'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
