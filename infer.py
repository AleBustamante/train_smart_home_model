#!/usr/bin/env python
"""
Prueba el modelo afinado (LFM2.5-350M + adaptador LoRA) en la terminal, sin servidor.

Carga el adaptador del Hub, lo fusiona con el modelo base y genera con el MISMO formato
de prompt que el entrenamiento (por eso importa `render_prompt` / `parse_completion`
de `lfm_format.py`).

Uso:
  # un ejemplo del split de test, comparando con lo esperado
  python infer.py

  # un ejemplo concreto del test
  python infer.py --example 7

  # tu propia frase, pero con el catálogo de tools y el contexto de un ejemplo
  python infer.py --message "enciende las luces del salón"

  # modo interactivo: escribes frases y ves la tool call generada
  python infer.py -i

  # ver el prompt exacto que recibe el modelo
  python infer.py --message "pon el ventilador de la despensa al 25 %" --show-prompt

  # otro checkpoint del repo (best | latest | checkpoints/checkpoint-1800)
  python infer.py --subfolder best

  # más rápido en CPU: cuantización int8 de las capas Linear (~1.8x)
  python infer.py --quantize int8

  # modo interactivo reutilizando el prefill del prefijo fijo (system + tools):
  # se codifica una vez y cada frase solo procesa sus propios tokens
  python infer.py -i
  python infer.py --prefix-cache on --message "enciende las luces del salón"
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path


def _requested_device() -> str:
    """Lee --device de sys.argv antes de importar torch (por defecto: cpu)."""
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == "--device" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--device="):
            return a.split("=", 1)[1]
    return "cpu"


if _requested_device() == "cpu":
    # peft carga el adaptador con safe_load_file(..., device=infer_device()), y
    # infer_device() devuelve "cuda" si el build de torch trae HIP, aunque el
    # modelo esté en CPU: eso hace un hipMemcpy y en ROCm/gfx1031 termina en
    # segfault (intermitente). Sin GPUs visibles, peft usa CPU y no toca HIP.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from data_utils import load_examples, split_examples
from lfm_format import IM_END, expected_from_example, parse_completion, render_prompt, same_outcome

DEFAULT_ADAPTER = "alejandro-bustamante/LFM2.5-350M-finetuned-smart-home"
DEFAULT_DATA = "alejandro-bustamante/LFM2.5-350M-finetuned-smart-home-dataset"
DEFAULT_BASE = "LiquidAI/LFM2.5-350M"


def hub_token() -> str | None:
    """Token del Hub: HF_TOKEN / HUGGINGFACE_HUB_TOKEN o el archivo .hf_token local."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token:
        return token.strip()
    for folder in (Path.cwd(), Path(__file__).resolve().parent):
        f = folder / ".hf_token"
        if f.is_file():
            token = f.read_text(encoding="utf-8").strip()
            if token:
                os.environ["HF_TOKEN"] = token  # lo usan también hf_hub_download de data_utils
                return token
    return None


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default=DEFAULT_ADAPTER,
                   help="Repo del Hub 'usuario/repo' o carpeta local con el adaptador")
    p.add_argument("--subfolder", default="final",
                   help="final | best | latest | checkpoints/checkpoint-N")
    p.add_argument("--base-model", default=DEFAULT_BASE,
                   help="Modelo base sin adaptador (debe coincidir con el del entrenamiento)")
    p.add_argument("--data", default=DEFAULT_DATA,
                   help="Repo del dataset, archivo .jsonl o carpeta local")
    p.add_argument("--data-file", default="chat_tools.jsonl")
    p.add_argument("--split", choices=["test", "val", "train"], default="test",
                   help="De dónde se toma el ejemplo (tools + contexto del hogar)")
    p.add_argument("--example", type=int, default=None, help="Índice dentro del split")
    p.add_argument("--seed", type=int, default=None, help="Aleatorio, para elegir el ejemplo")
    p.add_argument("--message", default=None, help="Frase propia en lugar de la del ejemplo")
    p.add_argument("-i", "--interactive", action="store_true", help="Pide frases por teclado")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.0,
                   help="0 = greedy (recomendado para tool calling)")
    p.add_argument("--device", default="cpu", choices=["auto", "cuda", "cpu"],
                   help="cpu por defecto (en GPU AMD/ROCm con gfx1031 la fusión del adaptador puede fallar)")
    p.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--quantize", default="none", choices=["none", "int8"],
                   help="int8 = cuantización dinámica de las capas Linear (2-3x más rápido en CPU)")
    p.add_argument("--threads", type=int, default=0,
                   help="Hilos de CPU (0 = núcleos físicos; con SMT, más hilos es más lento)")
    p.add_argument("--prefix-cache", default="auto", choices=["auto", "on", "off"],
                   help="Reutilizar la KV cache del prefijo fijo (system + tools) entre consultas "
                        "(auto = sí en modo -i)")
    p.add_argument("--show-prompt", action="store_true", help="Imprime el prompt completo")
    return p.parse_args()


def pick_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        raise SystemExit("[ERROR] --device cuda pedido pero torch.cuda.is_available() == False")
    return torch.device(choice)


def pick_dtype(choice: str, device: torch.device) -> torch.dtype:
    if choice == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[choice]


def pick_threads(requested: int) -> int:
    if requested > 0:
        return requested
    try:
        import psutil
        physical = psutil.cpu_count(logical=False)
        if physical:
            return physical
    except Exception:
        pass
    return min(8, os.cpu_count() or 1)


def load_model(adapter: str, subfolder: str, base_model: str, device: torch.device, dtype: torch.dtype,
               quantize: str = "none"):
    token = hub_token()
    if token:
        print("[modelo] usando HF_TOKEN autenticado")
    print(f"[modelo] tokenizer de {base_model}")
    tok = AutoTokenizer.from_pretrained(base_model, token=token)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    print(f"[modelo] cargando {base_model} en {device} ({dtype})")
    try:
        model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype, token=token)
    except TypeError:  # transformers < 4.56
        model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype, token=token)
    model = model.to(device)

    from peft import PeftModel
    if os.path.isdir(adapter) and subfolder and os.path.isdir(os.path.join(adapter, subfolder)):
        target, kw = os.path.join(adapter, subfolder), {}
    elif os.path.isdir(adapter):
        target, kw = adapter, {}
    else:
        target, kw = adapter, {"subfolder": subfolder, "token": token}
    print(f"[modelo] adaptador LoRA: {target}")
    model = PeftModel.from_pretrained(model, target, **kw)
    model = model.merge_and_unload().eval()
    if quantize == "int8" and device.type == "cpu":
        import warnings
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        print(f"[modelo] cuantizado int8 en {time.time() - t0:.1f}s")
    return tok, model


class PrefixCache:
    """Prefijo fijo (system + tools) codificado UNA vez y reutilizado por consulta.

    La caché de LFM2 guarda tanto la atención (KV) como el estado de las capas
    convolucionales, así que clonarla con deepcopy da el mismo estado que si se
    hubiera procesado el prompt completo desde cero.
    """

    def __init__(self, model):
        self.model = model
        self.cache = None
        self.n_tokens = 0
        self.build_time = 0.0

    @torch.no_grad()
    def build(self, input_ids: torch.Tensor) -> None:
        t0 = time.time()
        out = self.model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
        self.cache = out.cache
        self.n_tokens = int(input_ids.shape[1])
        self.build_time = time.time() - t0

    def clone(self):
        return copy.deepcopy(self.cache)


TOP_K = 50
REPETITION_PENALTY = 1.05


def _next_token(logits: torch.Tensor, generated: list[int], temperature: float) -> int:
    if not temperature or temperature <= 0:
        return int(torch.argmax(logits))
    scores = logits.float()
    if generated:
        ids = torch.unique(torch.tensor(generated, device=scores.device))
        vals = scores[ids]
        scores[ids] = torch.where(vals < 0, vals * REPETITION_PENALTY, vals / REPETITION_PENALTY)
    scores = scores / temperature
    k = min(TOP_K, scores.shape[-1])
    kth = torch.topk(scores, k).values[-1]
    scores = torch.where(scores < kth, torch.full_like(scores, float("-inf")), scores)
    probs = torch.softmax(scores, dim=-1)
    return int(torch.multinomial(probs, num_samples=1))


@torch.no_grad()
def generate(model, tok, prompt: str, max_new_tokens: int, temperature: float,
             prefix: "PrefixCache | None" = None):
    """Decodificación incremental a mano (transformers 5 ya no acepta cache en generate).

    Devuelve (texto, n_tokens_nuevos, prefill_s, decode_tok_s, total_s, n_tokens_entrada).
    """
    ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
    if prefix is not None and prefix.cache is not None and prefix.n_tokens < ids.shape[1]:
        cache = prefix.clone()
        input_ids = ids[:, prefix.n_tokens:]
    else:
        cache = None
        input_ids = ids
    eos = tok.convert_tokens_to_ids(IM_END)

    stamps: list[float] = []
    t0 = time.time()
    out = model(input_ids=input_ids, cache=cache, use_cache=True, logits_to_keep=1)
    cache = out.cache
    logits = out.logits[0, -1]
    stamps.append(time.time())

    generated: list[int] = []
    for _ in range(max_new_tokens):
        nxt = _next_token(logits, generated, temperature)
        generated.append(nxt)
        if nxt == eos:
            break
        out = model(input_ids=torch.tensor([[nxt]], device=model.device), cache=cache,
                    use_cache=True, logits_to_keep=1)
        cache = out.cache
        logits = out.logits[0, -1]
        stamps.append(time.time())

    total = time.time() - t0
    new_ids = torch.tensor(generated, device=model.device)
    text = tok.decode(new_ids, skip_special_tokens=False) if generated else ""
    prefill = stamps[0] - t0
    steps = len(stamps) - 1
    decode_tps = steps / (stamps[-1] - stamps[0]) if steps > 0 and stamps[-1] > stamps[0] else 0.0
    return text, len(generated), prefill, decode_tps, total, int(input_ids.shape[1])


def make_prompt(tok, system: str, tools: list[dict], utterance: str) -> str:
    messages = [{"role": "developer", "content": system}, {"role": "user", "content": utterance}]
    return render_prompt(tok, messages, tools)


def prefix_length(tok, system: str, tools: list[dict], utterance: str) -> int:
    """Tokens del prompt que no dependen de la frase (system + tools + plantilla).

    Se renderiza el mismo prompt con una frase vacía y se toma el prefijo de tokens
    común: así se respeta exactamente lo que genera la plantilla del tokenizer.
    """
    full = tok(make_prompt(tok, system, tools, utterance), add_special_tokens=False)["input_ids"]
    blank = tok(make_prompt(tok, system, tools, ""), add_special_tokens=False)["input_ids"]
    k = 0
    while k < min(len(full), len(blank)) and full[k] == blank[k]:
        k += 1
    return k


def main():
    args = parse_args()
    device = pick_device(args.device)
    threads = pick_threads(args.threads)
    torch.set_num_threads(threads)
    print(f"[cpu] {threads} hilos")
    tok, model = load_model(args.adapter, args.subfolder, args.base_model, device,
                            pick_dtype(args.dtype, device), args.quantize)

    print(f"[datos] {args.data} (split: {args.split})")
    rows = load_examples(args.data, args.data_file)
    train, val, test = split_examples(rows)
    pool = {"train": train, "val": val, "test": test}[args.split]
    if not pool:
        raise SystemExit(f"[ERROR] El split '{args.split}' está vacío en ese dataset.")
    rng = random.Random(args.seed)
    idx = args.example if args.example is not None else rng.randrange(len(pool))
    if not 0 <= idx < len(pool):
        raise SystemExit(f"[ERROR] --example {idx} fuera de rango; el split tiene {len(pool)} ejemplos.")
    ex = pool[idx]

    msgs = ex["messages"]
    system = next((m["content"] for m in msgs if m["role"] in ("developer", "system")), "")
    utterance = next((m["content"] for m in msgs if m["role"] == "user"), "")
    tools = ex["tools"]
    meta = ex.get("meta", {}) or {}
    expected = expected_from_example(msgs[-1]) if msgs[-1]["role"] == "assistant" else None

    print(f"\n[ejemplo] {args.split}[{idx}]  categoría={meta.get('category')} "
          f"dificultad={meta.get('difficulty')}  tools={len(tools)}")
    if expected is not None:
        print(f"[esperado] {json.dumps(expected, ensure_ascii=False)}")

    use_prefix = args.prefix_cache == "on" or (args.prefix_cache == "auto" and args.interactive)

    def run(text: str, prefix: PrefixCache | None = None):
        prompt = make_prompt(tok, system, tools, text)
        if args.show_prompt:
            print("-" * 100)
            print(prompt)
            print("-" * 100)
        n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"])
        raw, n, prefill, decode_tps, total, n_in = generate(
            model, tok, prompt, args.max_new_tokens, args.temperature, prefix)
        print(f"\n> {text}")
        print(f"[generado] {raw.strip()!r}")
        print(f"[parseado] {json.dumps(parse_completion(raw), ensure_ascii=False)}")
        if prefix is not None:
            print(f"[prefill] {n_prompt} tokens de prompt: {prefix.n_tokens} del prefijo (cacheado) "
                  f"+ {n_in} nuevos en {prefill:.2f}s ({n_in / prefill:.0f} tok/s)")
        else:
            print(f"[prefill] {n_prompt} tokens de prompt en {prefill:.2f}s "
                  f"({n_prompt / prefill:.0f} tok/s)")
        print(f"[decodificacion] {n} tokens en {total - prefill:.2f}s "
              f"({decode_tps:.1f} tok/s)")
        print(f"[total] {total:.2f}s")
        return raw

    prefix_cache: PrefixCache | None = None
    if use_prefix:
        k = prefix_length(tok, system, tools, utterance)
        prefix_ids = tok(make_prompt(tok, system, tools, utterance),
                         add_special_tokens=False, return_tensors="pt")["input_ids"][:, :k]
        prefix_cache = PrefixCache(model)
        prefix_cache.build(prefix_ids.to(model.device))
        print(f"\n[prefijo] {prefix_cache.n_tokens} tokens (system + tools) cacheados en "
              f"{prefix_cache.build_time:.2f}s ({prefix_cache.n_tokens / prefix_cache.build_time:.0f} tok/s)")
        print("[prefijo] cada consulta procesa solo sus tokens nuevos y reutiliza esta caché")

    if args.interactive:
        print("\nEscribe una frase y pulsa Enter. Línea vacía o Ctrl+D para salir.")
        print(f"Contexto fijo: {system.splitlines()[0][:90]}...")
        while True:
            try:
                text = input("\n>> ").strip()
            except EOFError:
                break
            if not text:
                break
            run(text, prefix_cache)
    else:
        text = args.message if args.message is not None else utterance
        raw = run(text, prefix_cache)
        if expected is not None and args.message is None:
            ok = same_outcome(parse_completion(raw), expected)
            print(f"\n[resultado] {'ACIERTO' if ok else 'FALLO'} respecto a lo esperado")


if __name__ == "__main__":
    main()
