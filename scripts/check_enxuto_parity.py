"""Paridade do system prompt entre treino (build) e inferência (agente).

Para cada estágio do pipeline DIN, renderiza o system message pelos dois
mecanismos com os MESMOS valores em todos os placeholders e exige igualdade
byte a byte:
  - build  : str.replace de cada {placeholder}      (como stages.py/templates)
  - agente : ChatPromptTemplate.format_messages      (como din_agent.py)

Se os mecanismos divergirem (ex.: braces literais, placeholder não preenchido
de um lado), treino e inferência veriam prompts diferentes — quebra a paridade
T3. schemas_info usa o DOMAIN_CONTEXT (contexto enxuto); os demais placeholders
usam sentinelas (o que importa é o mecanismo, não o conteúdo).

Uso: uv run python scripts/check_enxuto_parity.py
"""

import re

from inconfidente_agent.external_knowledge import DOMAIN_CONTEXT
from inconfidente_agent import prompts as P

from inconfidente_finetuning import templates

STAGE_TEMPLATE = {
    "schema_linking": P.schema_linking_prompt_template,
    "question_classification": P.query_classification_prompt_template,
    "easy_route": P.plan_easy_sql_prompt_template,
    "non_nested_route": P.non_nested_route_prompt_template,
    "nested_route": P.nested_route_prompt_template,
    "self_correction": P.self_correction_prompt_template,
    "error_correction": P.error_correction_prompt_template,
}


def _fill(name: str) -> str:
    return DOMAIN_CONTEXT if name == "schemas_info" else f"<<{name}>>"


def build_system(stage: str) -> str:
    """System renderizado pelo mecanismo do build (str.replace de tudo)."""
    raw = templates._RAW_SYSTEM[stage]
    out = raw
    for name in set(re.findall(r"{(\w+)}", raw)):
        out = out.replace("{" + name + "}", _fill(name))
    return out


def agent_system(template) -> str:
    """System renderizado pelo mecanismo do agente (ChatPromptTemplate)."""
    fill = {v: _fill(v) for v in template.input_variables}
    msgs = template.format_messages(**fill)
    sys_msgs = [m.content for m in msgs if m.type == "system"]
    return sys_msgs[0] if sys_msgs else ""


def main() -> int:
    all_ok = True
    for stage, tmpl in STAGE_TEMPLATE.items():
        b = build_system(stage)
        try:
            a = agent_system(tmpl)
        except Exception as e:
            print(f"DIFF {stage:24} agente falhou ao renderizar: {e}")
            all_ok = False
            continue
        same = a == b
        all_ok = all_ok and same
        print(f"{'OK  ' if same else 'DIFF'} {stage:24} "
              f"build={len(b)} agent={len(a)}")
        if not same:
            for i, (x, y) in enumerate(zip(b, a)):
                if x != y:
                    print(f"     1ª divergência @ char {i}")
                    print(f"       build : ...{b[max(0,i-25):i+25]!r}")
                    print(f"       agente: ...{a[max(0,i-25):i+25]!r}")
                    break
            else:
                print(f"     prefixos iguais; tamanhos diferem "
                      f"({len(b)} vs {len(a)})")
    print("\nPARIDADE:", "TODOS IGUAIS" if all_ok else "DIVERGENCIA")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
