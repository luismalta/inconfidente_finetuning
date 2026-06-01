"""Gates de qualidade aplicados no build.

- schema gate: nenhum SQL pode citar tabelas do schema errado.
- determinismo: SQL com ORDER BY/LIMIT/window exige tiebreaker.
- execução (quando o banco está no ar): gold_sql roda e retorna ≥1 linha;
  broken_sql falha de fato (mensagem capturada).
"""

import re

import sqlglot
import sqlglot.expressions as exp

from inconfidente_finetuning.schema import SourceQuestion

FORBIDDEN_TABLES = ("detalhes_despesa", "item_despesa", "fatura_despesa")

_FORBIDDEN_RE = re.compile(
    r"\b(" + "|".join(FORBIDDEN_TABLES) + r")\b", re.IGNORECASE
)


def schema_gate(sql: str) -> list[str]:
    """Retorna os nomes de tabelas proibidas encontradas (vazio = ok)."""
    return sorted(set(m.lower() for m in _FORBIDDEN_RE.findall(sql)))


def _all_sqls(q: SourceQuestion) -> list[str]:
    return [
        q.gold_sql,
        q.reasoning.self_correction.flawed_sql,
        q.reasoning.error_correction.broken_sql,
    ]


def determinism_gate(sql: str) -> str | None:
    """Mensagem de erro se faltar tiebreaker; ``None`` se ok.

    Heurística: se há ORDER BY com uma única chave e há LIMIT ou window
    function, exigimos uma segunda chave de ordenação (tiebreaker).
    """
    try:
        tree = sqlglot.parse_one(sql)
    except Exception:
        return None  # parsing tratado em outro gate; não bloqueia aqui

    order = tree.args.get("order")
    has_limit = tree.args.get("limit") is not None

    # ORDER BY de nível superior + LIMIT exige tiebreaker (a fronteira do
    # LIMIT é não-determinística em empates da chave única).
    if order is not None and has_limit:
        if len(order.expressions) < 2:
            return (
                "ORDER BY com chave única + LIMIT sem tiebreaker "
                "(adicione uma segunda coluna de ordenação estável)"
            )

    # ROW_NUMBER/NTILE atribuem valores sequenciais distintos: em empates de
    # chave única a atribuição é ambígua → resultado não-determinístico.
    # RANK/DENSE_RANK dão o MESMO valor a empates (determinístico por valor);
    # LAG/LEAD/SUM OVER sobre chave já única (ex.: mês após GROUP BY) idem.
    ranking = {"ROW_NUMBER", "NTILE"}
    for w in tree.find_all(exp.Window):
        fn = w.this
        fname = type(fn).__name__.upper().replace("_", "")
        sqlname = (
            fn.sql().split("(")[0].strip().upper().replace("_", "")
            if fn is not None
            else ""
        )
        is_ranking = any(r.replace("_", "") in (fname, sqlname) for r in ranking)
        if not is_ranking:
            continue
        wins_order = w.args.get("order")
        if wins_order is None or len(wins_order.expressions) < 2:
            return (
                "janela de ranking (ROW_NUMBER/RANK/...) com ORDER BY de "
                "chave única sem tiebreaker (adicione coluna estável, ex.: "
                "id ASC, dentro do OVER)"
            )
    return None


# --- estatísticas de distribuição de filtros (anti-overfit) ----------------

_MUNICIPIO_RE = re.compile(r"municipio\s*=", re.IGNORECASE)
_EXERCICIO_RE = re.compile(r"exercicio\s*=", re.IGNORECASE)
_CITY_RE = re.compile(r"municipio\s*=\s*'([^']+)'", re.IGNORECASE)
# colunas usadas em predicados WHERE (proxy de diversidade de filtros)
_PRED_RE = re.compile(
    r"(\w+)\s*(?:=|>|<|>=|<=|!=|<>|LIKE|ILIKE|IN|BETWEEN)", re.IGNORECASE
)


def gold_filter_flags(sql: str) -> dict:
    """Flags de filtro de um gold_sql (para o gate de distribuição).

    Retorna ``municipio``/``exercicio`` (bool), ``cities`` (lista) e
    ``filter_cols`` (colunas em predicados, exceto municipio/exercicio).
    """
    has_mun = bool(_MUNICIPIO_RE.search(sql))
    has_ex = bool(_EXERCICIO_RE.search(sql))
    cities = _CITY_RE.findall(sql)
    where_parts = re.split(r"\bWHERE\b", sql, flags=re.IGNORECASE)[1:]
    cols = {
        c.lower()
        for part in where_parts
        for c in _PRED_RE.findall(part)
        if c.lower() not in ("municipio", "exercicio")
    }
    return {
        "municipio": has_mun,
        "exercicio": has_ex,
        "cities": cities,
        "filter_cols": sorted(cols),
    }


def static_gates(q: SourceQuestion) -> list[str]:
    """Gates que não dependem do banco. Retorna lista de problemas."""
    problems: list[str] = []
    for sql in _all_sqls(q):
        bad = schema_gate(sql)
        if bad:
            problems.append(f"tabela(s) de schema proibido: {bad}")
    det = determinism_gate(q.gold_sql)
    if det:
        problems.append(det)
    return problems


# --- gates de execução (precisam do banco) ---------------------------------


def verify_gold(conn, sql: str) -> tuple[bool, int, str]:
    """Roda gold_sql. Retorna (ok, rowcount, erro)."""
    try:
        rows = conn.execute_query(sql)
        n = len(rows) if rows is not None else 0
        if n < 1:
            return False, 0, "retornou 0 linhas"
        return True, n, ""
    except Exception as e:  # noqa: BLE001
        return False, 0, f"{type(e).__name__}: {e}"


def capture_error(conn, broken_sql: str) -> tuple[bool, str]:
    """Roda broken_sql esperando falha. Retorna (falhou_de_fato, mensagem)."""
    try:
        conn.execute_query(broken_sql)
        return False, ""  # não falhou → broken_sql inválido
    except Exception as e:  # noqa: BLE001
        return True, f"{type(e).__name__}: {e}"
