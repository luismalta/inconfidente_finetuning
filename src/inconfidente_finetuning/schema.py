"""Modelos Pydantic para os registros-fonte autorados pelo professor.

Cada ``SourceQuestion`` é um registro rico que carrega o gold SQL + todo o
raciocínio-semente. O builder (``stages.py``) distribui esse raciocínio nos
4–6 exemplos de treino por etapa do pipeline DIN-SQL.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

Difficulty = Literal["easy", "medium", "hard"]
Persona = Literal["cidadao", "jornalista", "auditor", "gestor"]
Phrasing = Literal["imperativo", "interrogativo", "indireto"]

# easy → EASY, medium → NON-NESTED, hard → NESTED (regra do spec)
DIFFICULTY_TO_LABEL: dict[str, str] = {
    "easy": "EASY",
    "medium": "NON-NESTED",
    "hard": "NESTED",
}


class AnswerSpec(BaseModel):
    """Contrato de comparação do resultado (mesma semântica do benchmark)."""

    required_columns: list[str] = []
    optional_columns: list[str] = []
    numeric_tolerance: float = 0.0
    row_order: Optional[Literal["ordered", "irrelevant"]] = None


class SelfCorrection(BaseModel):
    """Par para a etapa self_correction: candidato com defeito → gold."""

    flawed_sql: str
    fix_rationale: str


class ErrorCorrection(BaseModel):
    """Par para a etapa error_correction.

    ``broken_sql`` deve falhar de fato no Postgres; a mensagem de erro real
    é capturada pelo gate de verificação (não é escrita à mão).
    """

    broken_sql: str
    fix_rationale: str


class Reasoning(BaseModel):
    """Raciocínio-semente autorado pelo professor para uma questão."""

    schema_links: list[str] = Field(..., min_length=1)
    schema_links_rationale: str
    classification_rationale: str
    intermediate_representation: Optional[str] = None
    trap_notes: Optional[str] = None
    tiebreaker_rationale: Optional[str] = None
    self_correction: SelfCorrection
    error_correction: ErrorCorrection


class SourceQuestion(BaseModel):
    id: str
    input: str
    persona: Persona
    phrasing_style: Phrasing
    difficulty: Difficulty
    tables: list[str] = Field(..., min_length=1)
    sql_features: list[str] = []
    tags: list[str] = []
    gold_sql: str
    answer_spec: AnswerSpec
    reasoning: Reasoning

    @property
    def label(self) -> str:
        return DIFFICULTY_TO_LABEL[self.difficulty]

    @model_validator(mode="after")
    def _check(self):
        # medium/hard exigem intermediate_representation (rotas não-easy)
        if self.difficulty in ("medium", "hard"):
            ir = self.reasoning.intermediate_representation
            if not ir or not ir.strip():
                raise ValueError(
                    f"{self.id}: difficulty={self.difficulty} exige "
                    "reasoning.intermediate_representation"
                )
        # candidatos de correção não podem ser idênticos ao gold
        gold = _norm(self.gold_sql)
        if _norm(self.reasoning.self_correction.flawed_sql) == gold:
            raise ValueError(
                f"{self.id}: self_correction.flawed_sql é igual ao gold_sql"
            )
        if _norm(self.reasoning.error_correction.broken_sql) == gold:
            raise ValueError(
                f"{self.id}: error_correction.broken_sql é igual ao gold_sql"
            )
        return self


def _norm(sql: str) -> str:
    return " ".join(sql.lower().split()).rstrip(";")
