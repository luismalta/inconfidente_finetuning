# inconfidente-finetuning

![Python](https://img.shields.io/badge/python-3.12.3-blue)

Builds the **fine-tuning datasets** used to specialize a Qwen3 model on the
**DIN-SQL pipeline** of [`inconfidente_agent`](../inconfidente_agent), and hosts
the training configs that consume them. Every generated example is
**execution-verified** against the `transparencia` PostgreSQL database before it
is accepted.

Dataset generation follows the spec in
[`../inconfidente_benchmark/docs/finetuning_dataset_spec.md`](../inconfidente_benchmark/docs/finetuning_dataset_spec.md).

## How it works

Each source question carries a gold SQL plus seed reasoning. The builder fans it
out into 4–6 training examples — one per DIN-SQL stage — in Qwen3 conversational
format. Every example is `<think>reasoning</think>` followed by the stage's
marked output.

Stages generated per question: `schema_linking`, `question_classification`, the
difficulty-specific route (`easy_route` / `non_nested_route` / `nested_route`),
`self_correction`, and `error_correction`.

There are three dataset-building paths:

| Path            | Command                                            | Reasoning source                     |
|-----------------|----------------------------------------------------|--------------------------------------|
| **Templated**   | `build-dataset`                                    | Seed reasoning authored per question |
| **Distilled**   | `capture_teacher_traces` → `build_distill_dataset` | A teacher model's real chain-of-thought |
| **Preference**  | `build_preference_dpo`                             | On-policy near-misses for DPO/ORPO   |

## Project structure

```
.
├── src/inconfidente_finetuning/
│   ├── build.py            # `build-dataset` — templated dataset builder
│   ├── subsample.py        # `subsample-dataset` — sample down an existing set
│   ├── stages.py           # DIN-stage expansion (question → training examples)
│   ├── templates.py        # System-prompt templates per stage
│   ├── schema.py           # SourceQuestion Pydantic model
│   ├── schema_info.py      # DDL introspection + cache
│   ├── verify.py           # Execution-verification gates
│   ├── holdout.py          # Held-out check against the benchmark set
│   ├── chat_format.py      # Qwen3 chat-template formatting
│   └── db.py               # PostgreSQL connection
├── scripts/
│   ├── capture_teacher_traces.py  # Run teacher over training questions → traces
│   ├── build_distill_dataset.py   # Traces → distilled SFT dataset
│   ├── build_preference_dpo.py    # On-policy preference pairs (DPO/ORPO)
│   ├── check_enxuto_parity.py     # Train/inference prompt parity check
│   └── rewrite_hard_ir_*.py       # Hard-question rewriting helpers
├── data/
│   ├── source_questions/batch_*.json      # Source questions (input to build-dataset)
│   ├── dev_ids.json / dev_questions.json  # Dev/selection split
│   └── MANIFEST.json                      # Progress tracker
├── train/                  # Training pipeline (separate uv env — see train/README.md)
└── output/                 # Generated datasets (git-ignored)
```

## Prerequisites

- **Python 3.12.3** and the **uv** package manager
- The `transparencia` database **populated** (used for execution verification).
  Bring it up from the ingest project:

  ```bash
  cd ../inconfidente-ingest-data && docker compose up -d
  ```

- A `.env` pointing at that database
  (`postgresql://admin:admin@localhost:5432/transparencia`).
- The `inconfidente_agent` and `inconfidente_benchmark` packages at their sibling
  paths (linked automatically by `uv sync` as editable dependencies).

## Usage

### Templated dataset

```bash
uv sync
uv run build-dataset                    # generate + execution-verify
uv run build-dataset --no-verify        # skip the execution gate (DB down)
uv run build-dataset --refresh-ddl      # re-introspect the schema DDL
uv run build-dataset --context enxuto   # DOMAIN_CONTEXT only (see below)
uv run build-dataset --strict-dist      # fail (not warn) on filter-distribution limits
```

`--context` mirrors the agent's `context_mode`, injected into `{schemas_info}`:

- `full` *(default)* — DDL + `DOMAIN_CONTEXT`
- `ddl_only` — raw DDL only
- `enxuto` — `DOMAIN_CONTEXT` only (no DDL)

Outputs land in `output/`: `train.jsonl`, `val.jsonl` (a `messages`-format
dataset consumed by the axolotl training configs in `train/`), and `report.json`
(counts, verification, distribution, issues). The JSONL is ready for
**train-on-responses-only** training (mask system + user): Qwen3 chat template,
`<think>` preserved in the assistant turn, EOS `<|im_end|>`.

### Distilled dataset

```bash
# 1. Capture the teacher's real per-stage reasoning over the training questions
uv run --project ../inconfidente_benchmark python scripts/capture_teacher_traces.py \
    --out traces.jsonl [--limit N]

# 2. Reformat the passing traces into an SFT dataset (rejection-sampled on EX)
uv run python scripts/build_distill_dataset.py --traces traces.jsonl --out-dir output_distill
```

### Preference dataset (DPO / ORPO)

```bash
uv run python scripts/build_preference_dpo.py --limit 10   # pilot
uv run python scripts/build_preference_dpo.py              # full set
```

### Subsample an existing dataset

```bash
uv run subsample-dataset --n 300 --out-dir output_v2 --val-frac 0.1
```

## Quality gates (reject an example)

- **Schema:** rejects SQL that references the agent-side tables
  (`detalhes_despesa` / `item_despesa` / `fatura_despesa`) — this dataset targets
  the `transparencia` schema.
- **Execution:** `gold_sql` must run and return ≥ 1 row; `broken_sql` must
  genuinely fail (the real error message is captured and injected into the
  `error_correction` example).
- **Determinism:** `ORDER BY` + `LIMIT` and `ROW_NUMBER` / `NTILE` windows
  require a tiebreaker.
- **Consistent classification:** difficulty ↔ label
  (easy ↔ EASY, medium ↔ NON-NESTED, hard ↔ NESTED).
- **Held-out:** `input` / `gold_sql` must not collide with the benchmark set
  (`../inconfidente_benchmark/data/`), which is the evaluation set.

## Adding questions

1. Create or edit `data/source_questions/batch_NN.json` (a list of records
   matching the `SourceQuestion` model in `src/inconfidente_finetuning/schema.py`).
2. Run `uv run build-dataset` and fix whatever the gates reject.
3. Keep the quotas balanced: ~⅓ per difficulty, the 4 personas, the 3 phrasing
   styles, broad `sql_features` coverage, and table variety (not only
   `fato_despesa`).

## Training

The actual fine-tuning runs from the **`train/`** subdirectory, which has its
own isolated uv environment and configs (SFT / ORPO / distillation, plus
learning-rate sweeps) — see [`train/README.md`](train/README.md).
