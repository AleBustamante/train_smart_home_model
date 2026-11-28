"""Carga del dataset chat_tools.jsonl (local o desde un repo de dataset en Hugging Face).

No se usa `datasets.load_dataset` a propósito: los esquemas de las tools y los `arguments`
cambian de un ejemplo a otro, y Arrow los unificaría añadiendo campos nulos, alterando el JSON.
"""
from __future__ import annotations

import json
import os
import random
from collections import defaultdict


def resolve_path(data: str, filename: str = "chat_tools.jsonl") -> str:
    """`data` puede ser un archivo local, una carpeta local o 'usuario/repo-dataset' en el Hub."""
    if os.path.isfile(data):
        return data
    if os.path.isdir(data):
        return os.path.join(data, filename)
    from huggingface_hub import hf_hub_download  # usa HF_TOKEN del entorno si el repo es privado
    return hf_hub_download(repo_id=data, filename=filename, repo_type="dataset")


def load_examples(data: str, filename: str = "chat_tools.jsonl") -> list[dict]:
    path = resolve_path(data, filename)
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            assert ex["messages"][-1]["role"] == "assistant", f"línea {i}: el último mensaje debe ser del asistente"
            rows.append(ex)
    return rows


def split_examples(rows: list[dict], seed: int = 0, fallback_val_frac: float = 0.05):
    """Separa por `meta.split` ('train' / 'val' / 'test'). El test NO se usa en entrenamiento."""
    by = defaultdict(list)
    for r in rows:
        by[r.get("meta", {}).get("split", "train")].append(r)
    train, val = by.get("train", []), by.get("val", [])
    if not val:
        print("[AVISO] No hay ejemplos con meta.split == 'val'. Se separa una fracción al azar de train; "
              "esto puede filtrar hogares entre train y val (la métrica de val será optimista).")
        rng = random.Random(seed)
        train = train[:]
        rng.shuffle(train)
        k = max(1, int(len(train) * fallback_val_frac))
        val, train = train[:k], train[k:]
    return train, val, by.get("test", [])
