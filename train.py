#!/usr/bin/env python
"""
Fine-tuning LoRA de LiquidAI/LFM2.5-350M para tool calling de domótica (Home Assistant).

Pensado para correr sin supervisión en una GPU de 12 GB (RTX 3060):
  * Sube a un repo de Hugging Face, en cada guardado, el adaptador LoRA y el checkpoint completo.
  * Puede reanudar desde el disco local o desde el Hub (si la máquina se reinicia o cambias de equipo).
  * Usa únicamente el token del entorno (HF_TOKEN); nunca requiere `huggingface-cli login`.

Uso típico:
  python train.py --data TU_USUARIO/domotica-dataset --hub-repo TU_USUARIO/lfm25-350m-domotica-lora
  python train.py --data ./chat_tools.jsonl --inspect          # revisión previa, no entrena
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from data_utils import load_examples, split_examples
from lfm_format import IM_END, TOOL_CALL_END, TOOL_CALL_START, render_completion, render_prompt

BASE_MODEL = "LiquidAI/LFM2.5-350M"
# Nombres de módulos de LFM2: atención (q/k/v/out_proj), convolución corta (in_proj/out_proj), MLP (w1/w2/w3).
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]


def parse_args():
    p = argparse.ArgumentParser()
    # datos
    p.add_argument("--data", required=True, help="Archivo/carpeta local o 'usuario/repo' de dataset en el Hub")
    p.add_argument("--data-file", default="chat_tools.jsonl", help="Nombre del archivo dentro del repo/carpeta")
    p.add_argument("--max-len", type=int, default=6144, help="Ejemplos más largos (en tokens) se descartan")
    p.add_argument("--max-train-samples", type=int, default=None, help="Para pruebas rápidas")
    # modelo / LoRA
    p.add_argument("--base-model", default=BASE_MODEL)
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=128)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    # optimización
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=2, help="Por GPU. Bájalo a 1 si hay OOM")
    p.add_argument("--grad-accum", type=int, default=8, help="Batch efectivo = batch-size * grad-accum")
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    # guardado / hub
    p.add_argument("--output-dir", default="runs/lfm25-350m-domotica")
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--eval-steps", type=int, default=100)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--save-total-limit", type=int, default=3, help="Checkpoints locales a conservar")
    p.add_argument("--hub-repo", default=None, help="'usuario/repo' del modelo; requiere HF_TOKEN con escritura")
    p.add_argument("--resume", choices=["auto", "hub", "no"], default="auto",
                   help="auto: continúa desde el último checkpoint LOCAL si existe. "
                        "hub: si no hay checkpoint local, descarga resume/ del repo (úsalo al cambiar de máquina)")
    p.add_argument("--report-to", default="none", help="none | tensorboard | wandb ...")
    p.add_argument("--inspect", action="store_true", help="Muestra cómo se tokeniza y sale (sin entrenar)")
    return p.parse_args()


# ----------------------------------------------------------------------------- datos
class TokenizedDataset(Dataset):
    def __init__(self, items: list[dict]):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def encode_example(tok, ex: dict) -> dict:
    prompt = render_prompt(tok, ex["messages"], ex["tools"])
    completion = render_completion(ex["messages"][-1])
    # add_special_tokens=False: la plantilla ya incluye <|startoftext|> en el texto.
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(completion, add_special_tokens=False)["input_ids"]
    return {
        "input_ids": p_ids + c_ids,
        "labels": [-100] * len(p_ids) + c_ids,  # la pérdida solo se calcula sobre la respuesta
        "n_prompt": len(p_ids),
    }


def build_dataset(tok, examples: list[dict], max_len: int, name: str) -> TokenizedDataset:
    items, dropped = [], 0
    for ex in examples:
        enc = encode_example(tok, ex)
        if len(enc["input_ids"]) > max_len:
            dropped += 1
            continue
        items.append({"input_ids": enc["input_ids"], "labels": enc["labels"]})
    lens = [len(i["input_ids"]) for i in items]
    comp = [sum(1 for x in i["labels"] if x != -100) for i in items]
    print(f"[{name}] {len(items)} ejemplos (descartados por longitud > {max_len}: {dropped}) | "
          f"tokens totales: min {min(lens)} / media {int(statistics.mean(lens))} / max {max(lens)} | "
          f"tokens de respuesta (con pérdida): media {statistics.mean(comp):.1f}")
    if dropped > 0.02 * len(examples):
        print(f"[AVISO] Se descartó más del 2% de {name}; considera subir --max-len.")
    return TokenizedDataset(items)


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        m = max(len(b["input_ids"]) for b in batch)
        m = int(math.ceil(m / 8) * 8)
        ids = torch.full((len(batch), m), self.pad_id, dtype=torch.long)
        lab = torch.full((len(batch), m), -100, dtype=torch.long)
        att = torch.zeros((len(batch), m), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            lab[i, :n] = torch.tensor(b["labels"])
            att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


def sanity_checks(tok, examples):
    """Falla pronto si la plantilla no hace lo esperado."""
    ex = examples[0]
    prompt = render_prompt(tok, ex["messages"], ex["tools"])
    first_tool = ex["tools"][0]["function"]["name"]
    if first_tool not in prompt:
        sys.exit(f"[ERROR] La plantilla de chat NO incluyó las tools en el prompt (no aparece '{first_tool}'). "
                 "Revisa la versión de transformers / la plantilla del tokenizer.")
    if not prompt.rstrip().endswith("assistant"):
        print("[AVISO] El prompt no termina en '<|im_start|>assistant'. Termina en:", repr(prompt[-60:]))
    for t in (TOOL_CALL_START, TOOL_CALL_END, IM_END, "<|startoftext|>"):
        ids = tok(t, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            sys.exit(f"[ERROR] '{t}' se tokeniza en {len(ids)} tokens ({ids}); debería ser un token especial único.")
    if tok.pad_token_id is None:
        print("[AVISO] El tokenizer no tiene pad_token; se usará eos_token como padding.")


def inspect(tok, examples):
    sanity_checks(tok, examples)
    for ex in random.Random(0).sample(examples, min(3, len(examples))):
        enc = encode_example(tok, ex)
        prompt_txt = tok.decode(enc["input_ids"][: enc["n_prompt"]], skip_special_tokens=False)
        comp_txt = tok.decode(enc["input_ids"][enc["n_prompt"]:], skip_special_tokens=False)
        print("=" * 100)
        print(f"id={ex.get('meta', {}).get('id')}  categoría={ex.get('meta', {}).get('category')}  "
              f"tokens: prompt={enc['n_prompt']} respuesta={len(enc['input_ids']) - enc['n_prompt']}")
        print("--- PROMPT (inicio) ---");  print(prompt_txt[:700])
        print("--- PROMPT (final) ---");   print(prompt_txt[-500:])
        print("--- RESPUESTA (con pérdida) ---"); print(comp_txt)
    print("=" * 100)
    print("Revisión OK. Comprueba a ojo que el prompt muestra la lista de tools y que la respuesta es la esperada.")


# ----------------------------------------------------------------------------- main
def load_model(name: str):
    kw = dict(device_map=None)
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, **kw)
    except TypeError:  # transformers antiguo
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, **kw)
    return model


def main():
    args = parse_args()
    set_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.base_model)
    rows = load_examples(args.data, args.data_file)
    train_rows, val_rows, test_rows = split_examples(rows, seed=args.seed)
    print(f"Ejemplos: train={len(train_rows)} val={len(val_rows)} test={len(test_rows)} (test no se usa)")
    if args.max_train_samples:
        train_rows = train_rows[: args.max_train_samples]

    if args.inspect:
        inspect(tok, train_rows)
        return
    sanity_checks(tok, train_rows)

    if not torch.cuda.is_available():
        sys.exit("[ERROR] No hay GPU CUDA disponible (torch.cuda.is_available() == False).")
    if not torch.cuda.is_bf16_supported():
        sys.exit("[ERROR] Esta GPU no soporta bf16.")
    torch.backends.cuda.matmul.allow_tf32 = True

    train_ds = build_dataset(tok, train_rows, args.max_len, "train")
    val_ds = build_dataset(tok, val_rows, args.max_len, "val")

    # ---- modelo + LoRA
    from peft import LoraConfig, get_peft_model
    model = load_model(args.base_model)
    model.config.use_cache = False
    try:
        model.enable_input_require_grads()
    except Exception:  # noqa: BLE001
        pass
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n_train == 0:
        sys.exit("[ERROR] LoRA no encontró módulos objetivo. Revisa LORA_TARGETS con print(model).")

    # ---- Hub
    sync = None
    if args.hub_repo:
        from hub_sync import HubSync, HubSyncCallback
        if not os.environ.get("HF_TOKEN"):
            sys.exit("[ERROR] --hub-repo requiere la variable de entorno HF_TOKEN.")
        sync = HubSync(args.hub_repo)
        here = os.path.dirname(os.path.abspath(__file__))
        files = {f: os.path.join(here, f) for f in ("train.py", "lfm_format.py", "data_utils.py", "hub_sync.py", "evaluate.py")
                 if os.path.exists(os.path.join(here, f))}
        os.makedirs(args.output_dir, exist_ok=True)
        cfg_path = os.path.join(args.output_dir, "train_config.json")
        with open(cfg_path, "w") as f:
            json.dump(vars(args), f, indent=2, default=str)
        files["train_config.json"] = cfg_path
        sync.check_write_access(files)  # aborta aquí si el token no sirve, no horas después
        print(f"[hub] Acceso de escritura verificado en {args.hub_repo}")

    # warmup_ratio fue eliminado en transformers 5.x: se calcula en pasos para ser compatible con 4.x y 5.x
    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    total_steps = math.ceil(args.epochs * steps_per_epoch)
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    print(f"Pasos por época: {steps_per_epoch} | pasos totales: {total_steps} | warmup: {warmup_steps}")

    targs = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch_fused",
        eval_strategy="steps", eval_steps=args.eval_steps,
        save_strategy="steps", save_steps=args.save_steps, save_total_limit=args.save_total_limit,
        metric_for_best_model="eval_loss", greater_is_better=False, load_best_model_at_end=False,
        logging_steps=args.logging_steps,
        report_to=args.report_to,
        remove_unused_columns=False,
        prediction_loss_only=True,  # evita acumular logits (vocab 65k) en GPU durante la evaluación
        label_names=["labels"],
        dataloader_num_workers=2,
        seed=args.seed, data_seed=args.seed,
    )
    trainer = Trainer(
        model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=Collator(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id),
        callbacks=[HubSyncCallback(sync)] if sync else [],
    )

    # ---- reanudación
    resume = None
    if args.resume in ("auto", "hub"):
        from transformers.trainer_utils import get_last_checkpoint
        if os.path.isdir(args.output_dir):
            resume = get_last_checkpoint(args.output_dir)
        if resume is None and args.resume == "hub" and sync is not None:
            resume = sync.download_resume(os.path.join(args.output_dir, "hub_resume"))
        print(f"[resume] {'reanudando desde ' + resume if resume else 'entrenamiento desde cero'}")

    trainer.train(resume_from_checkpoint=resume)
    print("Entrenamiento terminado.")


if __name__ == "__main__":
    main()
