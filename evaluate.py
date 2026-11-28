#!/usr/bin/env python
"""
Evalúa un adaptador LoRA generando de verdad (greedy) y comparando los tool calls con lo esperado.
Sirve para cualquier checkpoint, local o en el Hub, y puede correr en otra máquina.

Ejemplos:
  # último adaptador subido por la máquina de entrenamiento (repo privado: usa tu propio token)
  python evaluate.py --adapter TU_USUARIO/lfm25-350m-domotica-lora --subfolder latest --data TU_USUARIO/domotica-dataset --split val
  # un checkpoint concreto
  python evaluate.py --adapter TU_USUARIO/lfm25-350m-domotica-lora --subfolder checkpoints/checkpoint-300 --data ./chat_tools.jsonl --split test
  # adaptador local
  python evaluate.py --adapter runs/lfm25-350m-domotica/checkpoint-300 --data ./chat_tools.jsonl --split val --limit 200
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data_utils import load_examples, split_examples
from lfm_format import IM_END, expected_from_example, parse_completion, render_prompt, same_outcome


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True, help="Ruta local o 'usuario/repo' con el adaptador")
    p.add_argument("--subfolder", default=None, help="latest | best | final | checkpoints/checkpoint-N (solo repos del Hub)")
    p.add_argument("--base-model", default="LiquidAI/LFM2.5-350M")
    p.add_argument("--data", required=True)
    p.add_argument("--data-file", default="chat_tools.jsonl")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--out", default=None, help="JSONL con todas las predicciones")
    args = p.parse_args()

    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(args.base_model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16)
    kw = {"subfolder": args.subfolder} if args.subfolder and not os.path.isdir(args.adapter) else {}
    model = PeftModel.from_pretrained(model, args.adapter, **kw)
    model = model.merge_and_unload().to("cuda" if torch.cuda.is_available() else "cpu").eval()
    eos_id = tok.convert_tokens_to_ids(IM_END)

    rows = load_examples(args.data, args.data_file)
    train, val, test = split_examples(rows)
    examples = (val if args.split == "val" else test)
    if args.limit:
        examples = examples[: args.limit]
    print(f"Evaluando {len(examples)} ejemplos del split '{args.split}'")

    prompts = [render_prompt(tok, ex["messages"], ex["tools"]) for ex in examples]
    order = sorted(range(len(examples)), key=lambda i: len(prompts[i]))
    preds = {}
    for s in range(0, len(order), args.batch_size):
        idx = order[s: s + args.batch_size]
        enc = tok([prompts[i] for i in idx], add_special_tokens=False, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 eos_token_id=eos_id, pad_token_id=tok.pad_token_id)
        for j, i in enumerate(idx):
            text = tok.decode(out[j, enc["input_ids"].shape[1]:], skip_special_tokens=False)
            preds[i] = text
        print(f"  {min(s + args.batch_size, len(order))}/{len(order)}", end="\r")
    print()

    tot, ok = Counter(), Counter()
    by_diff_tot, by_diff_ok = Counter(), Counter()
    fails = defaultdict(list)
    records = []
    for i, ex in enumerate(examples):
        exp = expected_from_example(ex["messages"][-1])
        pred = parse_completion(preds[i])
        good = same_outcome(pred, exp)
        cat = ex.get("meta", {}).get("category", "?")
        diff = ex.get("meta", {}).get("difficulty", "?")
        tot[cat] += 1; ok[cat] += good
        by_diff_tot[diff] += 1; by_diff_ok[diff] += good
        if not good:
            fails[cat].append((ex["messages"][1]["content"], exp, preds[i]))
        records.append({"id": ex.get("meta", {}).get("id"), "category": cat, "difficulty": diff, "ok": good,
                        "utterance": ex["messages"][1]["content"], "expected": exp, "raw_pred": preds[i]})

    n, k = sum(tot.values()), sum(ok.values())
    print(f"\nPRECISIÓN GLOBAL: {k}/{n} = {100 * k / n:.1f}%")
    print("\nPor categoría:")
    for c in sorted(tot):
        print(f"  {c:18s} {ok[c]:4d}/{tot[c]:4d}  {100 * ok[c] / tot[c]:5.1f}%")
    print("\nPor dificultad:")
    for d in sorted(by_diff_tot):
        print(f"  {d:8s} {by_diff_ok[d]:4d}/{by_diff_tot[d]:4d}  {100 * by_diff_ok[d] / by_diff_tot[d]:5.1f}%")
    print("\nEjemplos de fallos (hasta 2 por categoría):")
    for c, lst in fails.items():
        for utt, exp, raw in lst[:2]:
            print(f"- [{c}] «{utt}»\n    esperado: {json.dumps(exp, ensure_ascii=False)}\n    generado: {raw.strip()}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\nPredicciones guardadas en {args.out}")


if __name__ == "__main__":
    main()
