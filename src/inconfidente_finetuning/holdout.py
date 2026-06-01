"""Checagem de contaminação: questões de treino não podem coincidir com o
benchmark (held-out de avaliação)."""

import json
from pathlib import Path

_BENCH_DIR = (
    Path(__file__).resolve().parents[3]
    / "inconfidente_benchmark"
    / "data"
)
_BENCH_FILES = ("benchmark_transparencia_v1.json", "exemplos_adicionais.json")


def _norm(s: str) -> str:
    return " ".join((s or "").lower().split()).rstrip(";")


def load_benchmark_keys() -> tuple[set[str], set[str]]:
    """Retorna (inputs_normalizados, gold_sqls_normalizados) do benchmark."""
    inputs: set[str] = set()
    golds: set[str] = set()
    for fname in _BENCH_FILES:
        path = _BENCH_DIR / fname
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            questions = data.get("benchmark_questions", [])
        else:
            questions = data
        for q in questions:
            inputs.add(_norm(q.get("input", "")))
            golds.add(_norm(q.get("gold_sql", "")))
    return inputs, golds


def holdout_problems(source_questions) -> list[str]:
    """Retorna problemas de contaminação encontrados."""
    bench_inputs, bench_golds = load_benchmark_keys()
    problems: list[str] = []
    for q in source_questions:
        if _norm(q.input) in bench_inputs:
            problems.append(f"{q.id}: input coincide com o benchmark")
        if _norm(q.gold_sql) in bench_golds:
            problems.append(f"{q.id}: gold_sql coincide com o benchmark")
    return problems
