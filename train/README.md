# train/ — Finetuning Qwen3-14B (axolotl, QLoRA)

Treina um **Qwen3-14B** no formato DIN-SQL do `inconfidente_agent`, usando o
dataset já gerado em `../output/{train,val}.jsonl`. Ambiente **isolado** (uv),
separado do `pyproject.toml` raiz porque o axolotl conflita com o `unsloth`
fixado lá.

## Pré-requisitos

- **uv** instalado.
- GPU NVIDIA. Alvo: **RTX 5070 Ti / 16 GB**. Blackwell (sm_120) exige PyTorch
  **cu128** (torch ≥2.7) e bitsandbytes ≥0.47 — já configurado no
  `pyproject.toml` daqui. Wheels cu124 (torch 2.6) só vão até sm_90 e quebram a
  quantização 4-bit com `CUDA error: no kernel image is available`.
- ~30 GB livres em disco (modelo base 4-bit + checkpoints + GGUF).
- Acesso ao Hugging Face para baixar `Qwen/Qwen3-14B` (`huggingface-cli login`
  se necessário).

## Fluxo

```bash
cd inconfidente-finetuning/train

# 1. Treino (uv sync + preprocess + train + merge-lora)
./run_training.sh
#    Smoke test rápido (preprocess + 10 passos, sem merge):
SMOKE=1 ./run_training.sh

# 2. Export para GGUF q4_k_m + Modelfile
./export_gguf.sh

# 3a. Servir no LM Studio (caminho usado neste projeto)
#     Coloque o GGUF na estrutura de modelos do LM Studio:
mkdir -p ~/.lmstudio/models/inconfidente/qwen3-14b-din
mv qwen3-14b-din-q4_k_m.gguf ~/.lmstudio/models/inconfidente/qwen3-14b-din/
#     O LM Studio detecta na aba "My Models". O chat template do Qwen3 já vem
#     nos metadados do GGUF — nada a configurar. Para GPU (RTX 5070 Ti), instale
#     um runtime CUDA em Settings → Runtimes; senão roda em CPU (lento).

# 3b. (alternativa) Servir no Ollama
ollama create inconfidente-din -f Modelfile
ollama run inconfidente-din
```

Saídas:
- `outputs/qwen3-14b-din/` — adapter QLoRA + checkpoints.
- `outputs/qwen3-14b-din/merged/` — modelo HF fundido (base + adapter).
- `qwen3-14b-din-q4_k_m.gguf` + `Modelfile` — prontos para o Ollama.

## Detalhes do treino

- **train-on-responses-only**: `roles_to_train: ["assistant"]` no YAML mascara
  system+user, como recomendado pelo README do gerador.
- **QLoRA 4-bit**, `lora_r=32 / alpha=32`, lr `2e-4`, 1 época, batch efetivo 8
  (micro_batch=1 × grad_accum=8) — espelha o notebook unsloth do repo.
- `sequence_len: 2048` (igual ao notebook). O maior exemplo tem ~2672 tokens,
  então alguns são truncados; cabe na VRAM com folga.
- EOS `<|im_end|>` e `chat_template: qwen3` batem com o formato produzido por
  `../src/inconfidente_finetuning/chat_format.py`.

## Memória em 16 GB

O setup já vem otimizado para caber nos 16 GB da RTX 5070 Ti:
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (no `run_training.sh`) —
  sem isto o upcast dos embeddings estoura por margem mínima na carga.
- **Liger kernels** com `liger_fused_linear_cross_entropy` (no YAML) — evita
  materializar os logits sobre o vocab de 151k do Qwen3 no backward.

`sample_packing` fica **desligado** de propósito: sem flash-attn na Blackwell,
o packing com SDPA pode vazar atenção entre exemplos (axolotl avisa "may result
in 0.0 loss"). Sem packing o treino é correto e cabe na VRAM.

Se ainda der OOM, edite `qwen3-14b-din.yml` em ordem de impacto:

1. Feche apps que usam a GPU (navegador, etc.) — liberam ~0,5–1 GB.
2. `lora_r: 16` (e `lora_alpha: 16`).
3. Reduza `sequence_len` para 1536 (atenção: o DDL no system prompt ocupa
   ~2,5k tokens; cortar demais faz o modelo perder o schema).

## Integração com os agentes

`inconfidente-din` fica disponível no Ollama e pode ser usado direto pelos
agentes (`AgentInterface`, provider `ollama`) no `inconfidente_agent` /
`inconfidente_benchmark`.
