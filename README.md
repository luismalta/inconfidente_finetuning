# inconfidente-finetuning

Geração do dataset de finetuning (qwen3 com raciocínio) para replicar o
**pipeline DIN-SQL** do `inconfidente_agent`. Implementa a especificação em
`../inconfidente_benchmark/docs/finetuning_dataset_spec.md`.

## Como funciona

O professor (Claude Code) autora **questões-fonte ricas** em
`data/source_questions/batch_NN.json` — cada registro tem o gold SQL + todo o
raciocínio-semente. O builder distribui esse raciocínio em 4–6 exemplos de
treino por questão (um por etapa do DIN) no formato conversacional do qwen3.

Etapas geradas por questão: `schema_linking`, `question_classification`, a rota
conforme a dificuldade (`easy_route` / `non_nested_route` / `nested_route`),
`self_correction` e `error_correction`. Cada exemplo é
`<think>raciocínio</think>` + a saída marcada da etapa.

## Pré-requisitos

O banco `transparencia` precisa estar **populado** (verificação por execução):

```bash
cd ../inconfidente-ingest-data && docker compose up -d   # sobe o Postgres
# (os dados já residem no volume; ver docker-compose.override.yml)
```

`.env` aponta para `admin/admin@localhost:5432/transparencia`.

## Uso

```bash
uv sync
uv run build-dataset                 # gera + verifica por execução
uv run build-dataset --no-verify     # pula o gate de execução (banco fora do ar)
uv run build-dataset --refresh-ddl   # reintrospecta a DDL do schema
uv run --extra chat build-dataset    # + valida o chat template do qwen3
```

Saídas em `output/`: `train.jsonl`, `val.jsonl` (formato `messages` pronto para
unsloth) e `report.json` (contagens, verificação, distribuição, problemas).
`data/MANIFEST.json` acompanha o progresso rumo a 300–600 questões.

## Gates de qualidade (falham o exemplo)

- **Schema:** rejeita SQL que cite `detalhes_despesa`/`item_despesa`/`fatura_despesa`
  (o dataset usa o schema `transparencia`).
- **Execução:** `gold_sql` roda e retorna ≥1 linha; `broken_sql` falha de fato
  (mensagem de erro real capturada e injetada no exemplo de error_correction).
- **Determinismo:** ORDER BY+LIMIT e janelas ROW_NUMBER/NTILE exigem tiebreaker.
- **Classificação coerente:** difficulty ↔ Label (easy↔EASY, medium↔NON-NESTED,
  hard↔NESTED).
- **Held-out:** `input`/`gold_sql` não podem coincidir com o benchmark
  (`../inconfidente_benchmark/data/`), que é o conjunto de avaliação.

## Adicionar questões

1. Crie/edite `data/source_questions/batch_NN.json` (lista de registros). O schema
   é `SourceQuestion` em `src/inconfidente_finetuning/schema.py`.
2. Rode `uv run build-dataset` e corrija o que os gates reprovarem.
3. Equilibre as cotas: ~1/3 por dificuldade, as 4 personas, os 3 phrasing styles,
   cobertura ampla de `sql_features` e variedade de tabelas (não só `fato_despesa`).

## Treino (fora do escopo desta entrega)

O `train.jsonl`/`val.jsonl` estão prontos para o unsloth: formato `messages` com
o chat template do qwen3, `<think>` preservado no turno do assistant, EOS
`<|im_end|>`. No treino, usar **train-on-responses-only** (mascarar system+user).
O script de treino unsloth não faz parte deste repositório.
