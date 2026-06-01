"""System prompts por etapa do pipeline DIN-SQL.

Reutiliza os textos dos prompts do ``inconfidente_agent`` (mesma instrução e
few-shot examples que o agente usa em produção), apenas injetando a DDL do
schema no placeholder ``{schemas_info}``.
"""

from inconfidente_agent.prompts.error_correction_prompt import (
    error_correction_system_message,
)
from inconfidente_agent.prompts.nested_route_prompt import (
    nested_route_system_message,
)
from inconfidente_agent.prompts.non_nested_route_prompt import (
    non_nested_route_system_message,
)
from inconfidente_agent.prompts.plan_easy_sql_prompt import (
    plan_easy_sql_system_message,
)
from inconfidente_agent.prompts.query_classification_prompt import (
    query_classification_system_message,
)
from inconfidente_agent.prompts.schema_linking import (
    schema_linking_system_message,
)
from inconfidente_agent.prompts.self_correction_prompt import (
    self_correction_system_message,
)

# Etapas (nós) do pipeline; a rota é escolhida por difficulty em stages.py
STAGES = (
    "schema_linking",
    "question_classification",
    "easy_route",
    "non_nested_route",
    "nested_route",
    "self_correction",
    "error_correction",
)

_RAW_SYSTEM: dict[str, str] = {
    "schema_linking": schema_linking_system_message,
    "question_classification": query_classification_system_message,
    "easy_route": plan_easy_sql_system_message,
    "non_nested_route": non_nested_route_system_message,
    "nested_route": nested_route_system_message,
    "self_correction": self_correction_system_message,
    "error_correction": error_correction_system_message,
}


def system_for(stage: str, ddl: str) -> str:
    """System message da etapa com a DDL injetada.

    Usa ``str.replace`` (não ``.format``) porque os textos contêm SQL com
    chaves e outros placeholders que não devem ser interpolados aqui.
    """
    raw = _RAW_SYSTEM[stage]
    return raw.replace("{schemas_info}", ddl)
