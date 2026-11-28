#!/usr/bin/env python
"""Muestra el progreso del entrenamiento leyendo trainer_state.json desde el repo del Hub.
Corre en TU máquina (con tu sesión/token), no en la de entrenamiento.

  python monitor.py TU_USUARIO/lfm25-350m-domotica-lora
"""
import json
import sys

from huggingface_hub import hf_hub_download

repo = sys.argv[1]
for sub in ("final", "latest"):
    try:
        path = hf_hub_download(repo, f"{sub}/trainer_state.json", repo_type="model", force_download=True)
        break
    except Exception:
        path = None
if path is None:
    sys.exit("Todavía no hay checkpoints subidos (no existe latest/trainer_state.json).")

st = json.load(open(path))
log = st["log_history"]
train = [(l["step"], l["loss"]) for l in log if "loss" in l]
evals = [(l["step"], l["eval_loss"]) for l in log if "eval_loss" in l]
print(f"Paso {st['global_step']}/{st.get('max_steps')}  |  época {st.get('epoch', 0):.2f}")
if train:
    print("Pérdida de entrenamiento (últimos 5):", ", ".join(f"{s}:{v:.4f}" for s, v in train[-5:]))
if evals:
    print("Pérdida de validación:", ", ".join(f"{s}:{v:.4f}" for s, v in evals))
    b = min(evals, key=lambda x: x[1])
    print(f"Mejor eval_loss: {b[1]:.4f} en el paso {b[0]}  (adaptador en best/)")
