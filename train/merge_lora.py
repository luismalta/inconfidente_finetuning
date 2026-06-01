"""Funde o adapter QLoRA no Qwen3-14B base e salva o modelo HF merged.

Substitui o `axolotl merge-lora`, cujo caminho memory_efficient é incompatível
com peft>=0.19 (TypeError: Linear.__init__() missing 'config'). Usa peft direto,
na CPU (bf16, ~28 GB nos 30 GB de RAM). A GPU de 16 GB é pequena demais para o
upcast do merge, e device_map="auto" empurra camadas para disco (peft então
exige offload_dir). O merge na CPU é mais lento mas robusto.

Nota de fidelidade: o adapter foi treinado sobre base NF4 (QLoRA); aqui ele é
fundido num base bf16 (sem o roundtrip NF4). A diferença é desprezível na
prática — é o procedimento padrão de merge de QLoRA.

Uso:  uv run python merge_lora.py
"""

import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# Parametrizável por env (gen2 usa outro base/adapter); defaults = gen1.
BASE = os.getenv("MERGE_BASE", "Qwen/Qwen3-14B")
ADAPTER = os.getenv("MERGE_ADAPTER", "./outputs/qwen3-14b-din")
OUT = os.getenv("MERGE_OUT", ADAPTER + "/merged")


def main() -> None:
    print(f">>> Carregando base {BASE} (bf16, CPU)...")
    base = AutoModelForCausalLM.from_pretrained(
        BASE,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )

    print(f">>> Aplicando adapter de {ADAPTER}...")
    model = PeftModel.from_pretrained(base, ADAPTER)

    print(">>> Fundindo (merge_and_unload)...")
    model = model.merge_and_unload(progressbar=True)

    # Shards pequenos (2 GB): o modelo bf16 ocupa ~26 GB de RAM e a serialização
    # copia 1 shard por vez; com 5 GB o pico estourava os 30 GB (OOM killer).
    print(f">>> Salvando modelo merged em {OUT}...")
    model.save_pretrained(OUT, safe_serialization=True, max_shard_size="2GB")
    AutoTokenizer.from_pretrained(BASE).save_pretrained(OUT)

    print(f">>> OK. Modelo HF merged em {OUT}")


if __name__ == "__main__":
    main()
