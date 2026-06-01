"""Validação do formato consumível pelo unsloth (qwen3 chat template).

O artefato primário é o JSONL ``messages``. Esta validação estrutural roda
sempre; a validação via ``apply_chat_template`` só roda se ``transformers`` e
o tokenizer do qwen3 estiverem disponíveis (extra ``chat``).
"""

QWEN3_MODEL_ID = "Qwen/Qwen3-8B"


def validate_structure(example: dict) -> list[str]:
    """Checa a estrutura mínima de um exemplo. Retorna problemas."""
    problems: list[str] = []
    msgs = example.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 3:
        return [f"{example.get('source_id')}: messages != [sys,user,asst]"]
    roles = [m.get("role") for m in msgs]
    if roles != ["system", "user", "assistant"]:
        problems.append(f"{example.get('source_id')}: papéis {roles}")
    for m in msgs:
        if not (m.get("content") or "").strip():
            problems.append(f"{example.get('source_id')}: content vazio")
    asst = msgs[-1].get("content", "")
    if "<think>" not in asst or "</think>" not in asst:
        problems.append(f"{example.get('source_id')}: assistant sem <think>")
    return problems


def try_apply_chat_template(
    examples: list[dict], model_id: str = QWEN3_MODEL_ID
) -> dict:
    """Tenta aplicar o chat template do qwen3 a todos os exemplos.

    Retorna um relatório; se ``transformers`` ou o tokenizer não estiverem
    disponíveis (ex.: offline), reporta ``skipped`` em vez de falhar.
    """
    try:
        from transformers import AutoTokenizer
    except Exception as e:  # noqa: BLE001
        return {"status": "skipped", "reason": f"transformers indisponível: {e}"}

    try:
        tok = AutoTokenizer.from_pretrained(model_id)
    except Exception as e:  # noqa: BLE001
        return {"status": "skipped", "reason": f"tokenizer indisponível: {e}"}

    eos = tok.eos_token or ""
    failures = 0
    for ex in examples:
        try:
            text = tok.apply_chat_template(
                ex["messages"], tokenize=False, add_generation_prompt=False
            )
            if eos and not text.rstrip().endswith(eos):
                # qwen3 fecha o turno do assistant com <|im_end|>; ok também
                if "<|im_end|>" not in text:
                    failures += 1
        except Exception:  # noqa: BLE001
            failures += 1
    return {
        "status": "ok",
        "model_id": model_id,
        "eos_token": eos,
        "failures": failures,
        "total": len(examples),
    }
