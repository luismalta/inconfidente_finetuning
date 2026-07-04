"""Expande um ``SourceQuestion`` nos exemplos de treino por etapa do DIN.

Cada exemplo é uma conversa ``messages`` (system + user + assistant), onde o
``assistant`` é ``<think>{raciocínio}</think>\n\n{marcador}: {saída}``.
"""

from inconfidente_finetuning.schema import SourceQuestion
from inconfidente_finetuning.templates import system_for

# Rota de geração de SQL conforme a dificuldade
_ROUTE_BY_DIFFICULTY = {
    "easy": "easy_route",
    "medium": "non_nested_route",
    "hard": "nested_route",
}


def _think(body: str) -> str:
    return f"<think>\n{body.strip()}\n</think>"


def _links_bracket(links: list[str]) -> str:
    return "[" + ", ".join(links) + "]"


def _schema_links_str(links: list[str]) -> str:
    return "Schema_links: " + _links_bracket(links)


def _assistant(think_body: str, output: str) -> str:
    return f"{_think(think_body)}\n\n{output}"


def _route_think(q: SourceQuestion) -> str:
    """Monta o corpo do <think> da etapa de rota a partir das peças."""
    parts: list[str] = [q.reasoning.schema_links_rationale.strip()]
    if q.reasoning.trap_notes:
        parts.append(q.reasoning.trap_notes.strip())
    ir = q.reasoning.intermediate_representation
    if ir and ir.strip():
        parts.append(f"Intermediate_representation: {ir.strip()}")
    if q.reasoning.tiebreaker_rationale:
        parts.append(q.reasoning.tiebreaker_rationale.strip())
    return "\n".join(parts)


def expand(q: SourceQuestion, ddl: str, pg_error: str) -> list[dict]:
    """Retorna a lista de exemplos (um por etapa aplicável).

    ``pg_error`` é a mensagem real do Postgres capturada para o ``broken_sql``
    da etapa error_correction (vazia em modo --no-verify).
    """
    links_out = _schema_links_str(q.reasoning.schema_links)
    bracket = _links_bracket(q.reasoning.schema_links)
    route_stage = _ROUTE_BY_DIFFICULTY[q.difficulty]
    examples: list[dict] = []

    def add(stage: str, user: str, assistant: str, system: str | None = None):
        examples.append(
            {
                "stage": stage,
                "source_id": q.id,
                "difficulty": q.difficulty,
                "messages": [
                    {
                        "role": "system",
                        "content": system
                        if system is not None
                        else system_for(stage, ddl),
                    },
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ],
            }
        )

    # 1) schema_linking
    add(
        "schema_linking",
        f"Q: {q.input} A:",
        _assistant(q.reasoning.schema_links_rationale, links_out),
    )

    # 2) question_classification
    add(
        "question_classification",
        f"Q: {q.input} Schema Linking: {bracket} A:",
        _assistant(
            q.reasoning.classification_rationale, f'Label: "{q.label}"'
        ),
    )

    # 3) rota conforme dificuldade
    if route_stage == "easy_route":
        route_think = q.reasoning.schema_links_rationale
        if q.reasoning.trap_notes:
            route_think += "\n" + q.reasoning.trap_notes
        if q.reasoning.tiebreaker_rationale:
            route_think += "\n" + q.reasoning.tiebreaker_rationale
        user = f"Q: {q.input} Schema_links: {bracket} SQL:"
    else:
        route_think = _route_think(q)
        user = f"Q: {q.input} Schema Links: {bracket} A:"
    add(route_stage, user, _assistant(route_think, f"SQL: {q.gold_sql}"))

    # 4) self_correction — pergunta + SQL a revisar vão no SYSTEM (placeholders
    # {input}/{sql} do template), espelhando o agente; user = instrução fixa
    # do template. Antes a pergunta/SQL iam no user e {input}/{sql} ficavam
    # literais no system → mismatch treino/inferência (corrigido: T3).
    sc = q.reasoning.self_correction
    sc_system = (
        system_for("self_correction", ddl)
        .replace("{input}", q.input)
        .replace("{sql}", sc.flawed_sql)
    )
    add(
        "self_correction",
        "Review and correct the SQL above if necessary.",
        _assistant(sc.fix_rationale, f"Fixed SQL QUERY: {q.gold_sql}"),
        system=sc_system,
    )

    # 5) error_correction
    ec = q.reasoning.error_correction
    err = pg_error or "<erro do Postgres capturado na verificação>"
    ec_user = (
        f"The original SQL query was: {ec.broken_sql}\n"
        f"The error message returned was: {err}\n"
        "Based on this, correct the SQL query."
    )
    add(
        "error_correction",
        ec_user,
        _assistant(ec.fix_rationale, q.gold_sql),
    )

    return examples
