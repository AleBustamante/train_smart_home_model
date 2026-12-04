#!/usr/bin/env python
"""
Evaluación del modelo afinado sobre el split de TEST, con control térmico agresivo.

Qué hace:
  * Genera de verdad (greedy) y compara las tool calls con lo esperado usando
    `lfm_format.same_outcome`, la misma métrica de `evaluate.py` y del entrenamiento.
  * Refrigera en bucle cerrado: el prompt se procesa en trozos y la decodificación se
    frena token a token; antes de cada trozo se lee la temperatura (junction/edge de
    amdgpu, con respaldo de `rocm-smi`), se duerme para no superar el ciclo de trabajo
    y se pausa si se supera el umbral blando. Si se llega al umbral duro, aborta.
  * Guarda cada ejemplo en `predictions.jsonl` en cuanto termina y reanuda desde ahí
    (el stack ROCm/gfx1031 de este portátil revienta de forma intermitente con SIGSEGV;
    `run_eval.sh` relanza el proceso automáticamente).
  * Al terminar escribe `report.md` (detallado) y `summary.json`.

Ejemplos:
  HF_HOME=$PWD/.hf_home .venv/bin/python evaluate_test.py --out-dir eval/test_final
  HF_HOME=$PWD/.hf_home .venv/bin/python evaluate_test.py --limit 5 --out-dir eval/smoke
  ./run_eval.sh                       # recomendado: relanza solo si hay un fallo del stack
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from data_utils import load_examples, resolve_path, split_examples
from lfm_format import IM_END, expected_from_example, parse_completion, render_prompt, same_outcome

DEFAULT_ADAPTER = "alejandro-bustamante/LFM2.5-350M-finetuned-smart-home"
DEFAULT_DATA = "alejandro-bustamante/LFM2.5-350M-finetuned-smart-home-dataset"
DEFAULT_BASE = "LiquidAI/LFM2.5-350M"

EXIT_OK, EXIT_THERMAL, EXIT_NO_SENSOR, EXIT_MISMATCH = 0, 3, 4, 5


# --------------------------------------------------------------------------- térmica
class ThermalAbort(RuntimeError):
    """La GPU superó el umbral duro o dejó de dar lecturas."""


def _read_int(path) -> int | None:
    if not path:
        return None
    try:
        return int(Path(path).read_text().strip())
    except Exception:  # EBUSY mientras el dispositivo está suspendido, permisos, ...
        return None


def find_gpu_sensors() -> dict:
    """hwmon de la GPU discreta (el que expone `junction`)."""
    found = []
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
        for h in sorted((card / "device").glob("hwmon/hwmon*")):
            labels = {}
            for lbl in h.glob("temp*_label"):
                try:
                    labels[lbl.read_text().strip().lower()] = h / (lbl.name[: -len("_label")] + "_input")
                except Exception:
                    pass
            if "junction" in labels or "edge" in labels:
                found.append({
                    "card": card.name,
                    "junction": labels.get("junction"),
                    "edge": labels.get("edge"),
                    "mem": labels.get("mem"),
                    "power": h / "power1_average",
                })
    for entry in found:
        if entry["junction"] is not None:
            return entry
    return found[0] if found else {"card": None, "junction": None, "edge": None, "mem": None, "power": None}


def rocm_temperature(index: int) -> dict | None:
    """Respaldo con `rocm-smi` (despierta la GPU y da al menos la temperatura de borde)."""
    try:
        out = subprocess.run(["rocm-smi", "-d", str(index), "--showtemp", "--json"],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return None
    for line in reversed(out.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            data = json.loads(line)
        except Exception:
            continue
        for values in data.values():
            for key, value in values.items():
                if "edge" in key.lower():
                    try:
                        return {"junction": None, "edge": float(value), "mem": None, "power": None}
                    except (TypeError, ValueError):
                        return None
    return None


class ThermalGuard:
    """Lazo cerrado de temperatura: trocea el trabajo y enfría entre trozos.

    Reglas duras:
      * no se empieza ningún trozo con el sensor más caliente por encima de `soft`;
        en ese caso se espera, sin calcular, hasta bajar de `resume`;
      * entre trozos se duerme para no superar `duty` de ocupación media;
      * al llegar a `hard` (o tras `max_unknown` segundos sin lecturas) se aborta.
    """

    def __init__(self, soft: float, resume: float, hard: float, duty: float, min_gap: float,
                 poll: float, max_cooldown: float, csv_path: Path, title: str = ""):
        self.soft, self.resume, self.hard = soft, resume, hard
        self.duty, self.min_gap, self.poll, self.max_cooldown = duty, min_gap, poll, max_cooldown
        self.sensors = find_gpu_sensors()
        self.rocm_index = int(self.sensors["card"][4:]) if self.sensors.get("card") else 1
        self.hot_sensor = "junction" if self.sensors.get("junction") else "edge"

        self.abort = threading.Event()
        self.reason = ""
        self._lock = threading.Lock()
        self._latest: tuple[float, dict] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self.n_samples = 0
        self.max_junction = 0.0
        self.max_edge = 0.0
        self.max_power = 0.0
        self.pauses = 0
        self.paused_s = 0.0
        self.longest_pause = 0.0
        self.busy_s = 0.0
        self.gap_s = 0.0
        self.t_start = time.time()

        new = not csv_path.exists() or csv_path.stat().st_size == 0
        self._fh = open(csv_path, "a", encoding="utf-8", newline="")
        self._csv = csv.writer(self._fh)
        if new:
            self._csv.writerow(["iso", "run", "kind", "junction_c", "edge_c", "mem_c", "power_w", "example", "note"])
        self._title = title

    # ------------------------------------------------------------------ lectura
    def sample(self) -> dict | None:
        j = _read_int(self.sensors.get("junction"))
        e = _read_int(self.sensors.get("edge"))
        m = _read_int(self.sensors.get("mem"))
        p = _read_int(self.sensors.get("power"))
        if j is None and e is None:
            return rocm_temperature(self.rocm_index)
        return {"junction": j / 1000 if j is not None else None,
                "edge": e / 1000 if e is not None else None,
                "mem": m / 1000 if m is not None else None,
                "power": p / 1e6 if p is not None else None}

    @staticmethod
    def _hot(s: dict) -> float:
        return max(v for v in (s.get("junction"), s.get("edge"), s.get("mem")) if v is not None)

    def current(self) -> tuple[float, dict] | None:
        with self._lock:
            return self._latest

    def hot_now(self) -> float:
        latest = self.current()
        return self._hot(latest[1]) if latest else 0.0

    def _fresh(self, max_age: float | None) -> dict | None:
        latest = self.current()
        if max_age is not None and latest and time.time() - latest[0] <= max_age:
            return latest[1]
        for _ in range(6):
            s = self.sample()
            if s is not None:
                self._record(s)
                return s
            if self.abort.is_set():
                break
            time.sleep(0.2)
        return None

    def _record(self, s: dict, kind: str = "sample", example: int | None = None, note: str = "") -> None:
        with self._lock:
            self._latest = (time.time(), s)
            self.n_samples += 1
            if s.get("junction") is not None:
                self.max_junction = max(self.max_junction, s["junction"])
            if s.get("edge") is not None:
                self.max_edge = max(self.max_edge, s["edge"])
            if s.get("power") is not None:
                self.max_power = max(self.max_power, s["power"])
            self._csv.writerow([
                datetime.now().isoformat(timespec="seconds"), self._title, kind,
                "" if s.get("junction") is None else f"{s['junction']:.0f}",
                "" if s.get("edge") is None else f"{s['edge']:.0f}",
                "" if s.get("mem") is None else f"{s['mem']:.0f}",
                "" if s.get("power") is None else f"{s['power']:.1f}",
                "" if example is None else example, note,
            ])
            hot = self._hot(s)
            if hot >= self.hard and not self.abort.is_set():
                self.reason = (f"temperatura {hot:.0f} °C >= límite duro {self.hard:.0f} °C "
                               f"(sensor {self.hot_sensor})")
                self.abort.set()

    # ------------------------------------------------------------------ hilo de vigilancia
    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="thermal-guard", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        unknown_since = time.time()
        while not self._stop.wait(self.poll):
            s = self.sample()
            if s is None:
                if time.time() - unknown_since > 30 and not self.abort.is_set():
                    self.reason = "más de 30 s sin lecturas de temperatura (aborto por seguridad)"
                    self.abort.set()
                continue
            unknown_since = time.time()
            self._record(s)

    def stats(self) -> dict:
        return {"run": self._title, "elapsed_s": round(time.time() - self.t_start, 1),
                "max_junction_c": self.max_junction or None, "max_edge_c": self.max_edge or None,
                "max_power_w": self.max_power or None, "pauses": self.pauses,
                "paused_s": round(self.paused_s, 1), "longest_pause_s": round(self.longest_pause, 1),
                "samples": self.n_samples, "busy_s": round(self.busy_s, 1),
                "gap_s": round(self.gap_s, 1), "abort_reason": self.reason or None,
                "gpu": gpu_name_safe(), "soft_c": self.soft, "resume_c": self.resume,
                "hard_c": self.hard, "duty_target": self.duty}

    def stop(self, keep_open: bool = False) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._fh.flush()
        if not keep_open:
            self._fh.close()

    # ------------------------------------------------------------------ control
    def _sleep(self, seconds: float) -> None:
        end = time.time() + seconds
        while True:
            if self.abort.is_set():
                raise ThermalAbort(self.reason)
            left = end - time.time()
            if left <= 0:
                return
            time.sleep(min(0.1, left))

    def _pause(self, why: str, example: int | None, quiet: bool = False, target: float | None = None) -> None:
        target = self.resume if target is None else target
        t0 = time.time()
        self.pauses += 1
        latest = self.current()
        self._record(latest[1] if latest else {"junction": None, "edge": None}, kind="pause",
                     example=example, note=why)
        if not quiet:
            print(f"  [térmica] pausa: {why}; enfriando hasta <= {target:.0f} °C", flush=True)
        while True:
            if self.abort.is_set():
                raise ThermalAbort(self.reason)
            s = self._fresh(None)
            if s is not None and self._hot(s) <= target:
                break
            if time.time() - t0 > self.max_cooldown:
                self.reason = (f"la GPU no bajó de {target:.0f} °C en {self.max_cooldown:.0f} s "
                               f"(última lectura: {self._hot(s) if s else 'sin datos'} °C)")
                self.abort.set()
                raise ThermalAbort(self.reason)
            time.sleep(0.1)
        spent = time.time() - t0
        self.paused_s += spent
        self.longest_pause = max(self.longest_pause, spent)
        self._record(s, kind="resume", example=example, note=f"{spent:.1f}s")
        if not quiet or spent > 2:
            print(f"  [térmica] reanudando tras {spent:.1f} s a {self._hot(s):.0f} °C", flush=True)

    def before_work(self, example: int) -> None:
        if self.abort.is_set():
            raise ThermalAbort(self.reason)
        s = self._fresh(0.5)
        if s is None:
            self.reason = "no se pudo leer la temperatura de la GPU (aborto por seguridad)"
            self.abort.set()
            raise ThermalAbort(self.reason)
        if self._hot(s) > self.soft:
            self._pause(f"{self._hot(s):.0f} °C > blando {self.soft:.0f} °C", example)

    def throttle(self, elapsed: float, example: int) -> None:
        """Enfría tras un trozo de cálculo: ciclo de trabajo + umbral blando."""
        self.busy_s += elapsed
        wait = elapsed * (1.0 / self.duty - 1.0)
        if wait > 0:
            self.gap_s += wait
            self._sleep(wait)
        # Lectura SIEMPRE fresca: el sensor responde en décimas de segundo y una muestra
        # cacheada oculta la subida del trozo que acaba de terminar.
        s = self._fresh(None)
        if s is None:
            self.reason = "sin lecturas de temperatura durante la generación (aborto por seguridad)"
            self.abort.set()
            raise ThermalAbort(self.reason)
        if self._hot(s) >= self.soft:
            # Se enfría solo lo necesario para que el siguiente trozo no pase del umbral blando:
            # el sensor de este chip sube ~60 °C/s a plena potencia (medido), con margen -> 80 °C/s.
            rise = max(6.0, min(12.0, 60.0 * elapsed))  # banda mínima de 6 °C de margen
            self._pause(f"{self._hot(s):.0f} °C >= blando {self.soft:.0f} °C", example,
                        quiet=True, target=max(self.resume, self.soft - rise))


# --------------------------------------------------------------------------- modelo
def load_model(base_model: str, adapter: str, subfolder: str | None, device: torch.device):
    tok = AutoTokenizer.from_pretrained(base_model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16)
    except TypeError:  # transformers antiguo
        model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16)

    if os.path.isdir(adapter) and subfolder and os.path.isdir(os.path.join(adapter, subfolder)):
        target, kw = os.path.join(adapter, subfolder), {}
    elif os.path.isdir(adapter):
        target, kw = adapter, {}
    else:
        target, kw = adapter, ({"subfolder": subfolder} if subfolder else {})
    # El adaptador se carga y fusiona en CPU: en ROCm/gfx1031 peft hace
    # safe_load_file(device="cuda") y ese hipMemcpy revienta (ver README).
    try:
        model = PeftModel.from_pretrained(model, target, torch_device="cpu", **kw)
    except TypeError:
        model = PeftModel.from_pretrained(model, target, **kw)
    return tok, model.merge_and_unload().to(device).eval()


def _forward(model, input_ids: torch.Tensor, cache):
    kwargs = {"input_ids": input_ids, "use_cache": True, "logits_to_keep": 1}
    if cache is not None:
        kwargs["cache"] = cache
    try:
        return model(**kwargs)
    except TypeError:  # transformers 4.x
        kwargs.pop("logits_to_keep", None)
        if cache is not None:
            kwargs["past_key_values"] = kwargs.pop("cache")
        return model(**kwargs)


def _cache_of(out):
    cache = getattr(out, "cache", None)
    return cache if cache is not None else getattr(out, "past_key_values", None)


@torch.no_grad()
def greedy_generate(model, tok, prompt: str, max_new_tokens: int, stop_ids: set[int],
                    guard: ThermalGuard, example: int, prefill_chunk: int):
    """Prefill troceado + decodificación greedy frenada por temperatura.

    Devuelve (texto, n_generados, prefill_s, decode_s, abortado, n_tokens_prompt).
    """
    ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
    n_prompt = int(ids.shape[1])

    cache, out, prefill_s = None, None, 0.0
    t0 = time.time()
    for start in range(0, n_prompt, prefill_chunk):
        t = time.time()
        out = _forward(model, ids[:, start: start + prefill_chunk], cache)
        cache = _cache_of(out)
        elapsed = time.time() - t
        prefill_s += elapsed
        guard.throttle(elapsed, example)
    logits = out.logits[0, -1]

    generated: list[int] = []
    aborted = False
    decode_s = 0.0
    t1 = time.time()
    for _ in range(max_new_tokens):
        nxt = int(torch.argmax(logits))
        if nxt in stop_ids:
            break
        generated.append(nxt)
        if guard.abort.is_set():
            aborted = True
            break
        t = time.time()
        out = _forward(model, torch.tensor([[nxt]], device=model.device), cache)
        cache = _cache_of(out)
        logits = out.logits[0, -1]
        elapsed = time.time() - t
        decode_s += elapsed
        guard.throttle(elapsed, example)
    text = tok.decode(torch.tensor(generated, device=model.device), skip_special_tokens=False) if generated else ""
    return text, len(generated), prefill_s, decode_s, aborted, n_prompt


# --------------------------------------------------------------------------- métricas
def _n(v):
    """Normalización equivalente a la de `same_outcome` (solo para diagnosticar argumentos)."""
    if isinstance(v, str):
        return v.strip().casefold()
    if isinstance(v, (list, tuple)):
        return tuple(sorted(_n(x) for x in v))
    if isinstance(v, dict):
        return tuple(sorted((k, _n(x)) for k, x in v.items()))
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def classify(pred: dict, exp: dict) -> tuple[str, list[dict]]:
    if pred["type"] == "parse_error":
        return "error_de_parseo", []
    if exp["type"] == "no_tool":
        return ("ok", []) if pred["type"] == "no_tool" else ("falsa_llamada", [])
    if pred["type"] == "no_tool":
        return "llamada_omitida", []

    exp_names = Counter(c["name"] for c in exp["calls"])
    pred_names = Counter(c["name"] for c in pred["calls"])
    if exp_names != pred_names:
        return ("herramienta_erronea", []) if not (set(exp_names) & set(pred_names)) \
            else ("llamadas_de_mas_o_de_menos", [])

    pool: dict[str, list[dict]] = defaultdict(list)
    for c in pred["calls"]:
        pool[c["name"]].append(c)
    issues = []
    for ec in exp["calls"]:
        pc = pool[ec["name"]].pop(0)
        ea = {k: v for k, v in ec["arguments"].items() if v is not None}
        pa = {k: v for k, v in pc["arguments"].items() if v is not None}
        for k, v in ea.items():
            if k not in pa:
                issues.append({"key": k, "problem": "falta", "expected": v})
            elif _n(v) != _n(pa[k]):
                issues.append({"key": k, "problem": "valor", "expected": v, "got": pa[k]})
        for k in pa.keys() - ea.keys():
            issues.append({"key": k, "problem": "sobra", "got": pa[k]})
    return ("ok" if not issues else "argumentos_erroneos"), issues


def arg_key_stats(exp: dict, pred: dict, tot: Counter, ok: Counter) -> None:
    if exp["type"] != "tool_calls" or pred["type"] != "tool_calls":
        return
    pool: dict[str, list[dict]] = defaultdict(list)
    for c in pred["calls"]:
        pool[c["name"]].append(c)
    for ec in exp["calls"]:
        if not pool[ec["name"]]:
            continue
        pc = pool[ec["name"]].pop(0)
        for k, v in ec["arguments"].items():
            if v is None:
                continue
            tot[k] += 1
            if k in pc["arguments"] and _n(pc["arguments"][k]) == _n(v):
                ok[k] += 1


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}%" if n else "—"


def pctl(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    return xs[min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))]


def md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gpu_name_safe() -> str:
    """Nombre de la GPU sin arriesgar una inicialización de CUDA (el reporte puede
    generarse sin tocar la GPU, y en gfx1031 inicializarla de más provoca SIGSEGV)."""
    try:
        if not torch.cuda.is_initialized():
            return "GPU no inicializada en este proceso"
        p = torch.cuda.get_device_properties(0)
        return f"{p.name} ({p.total_memory / 1e9:.1f} GB, {p.gcnArchName})"
    except Exception:
        return "CPU o GPU no disponible"


def git_rev() -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                               timeout=5).stdout.strip()
        return f"{rev}{' (con cambios sin confirmar)' if dirty else ''}"
    except Exception:
        return "desconocido"


# --------------------------------------------------------------------------- reporte
def write_report(out_dir: Path, meta: dict, records: list[dict], runs: list[dict],
                 aborted_reason: str | None) -> dict:
    records = sorted(records, key=lambda r: r["index"])
    n = len(records)
    k = sum(1 for r in records if r["ok"])
    by_cat = defaultdict(lambda: [0, 0])
    by_diff = defaultdict(lambda: [0, 0])
    by_type = defaultdict(lambda: [0, 0])
    by_calls = defaultdict(lambda: [0, 0])
    errors = Counter()
    cat_errors = defaultdict(Counter)
    arg_tot, arg_ok = Counter(), Counter()
    for r in records:
        by_cat[r["category"]][0] += 1
        by_cat[r["category"]][1] += r["ok"]
        by_diff[r["difficulty"]][0] += 1
        by_diff[r["difficulty"]][1] += r["ok"]
        by_type[r["expected_type"]][0] += 1
        by_type[r["expected_type"]][1] += r["ok"]
        by_calls[r["n_expected_calls"]][0] += 1
        by_calls[r["n_expected_calls"]][1] += r["ok"]
        if not r["ok"]:
            errors[r["error_type"]] += 1
            cat_errors[r["category"]][r["error_type"]] += 1
        arg_key_stats(r["expected"], r["pred"], arg_tot, arg_ok)

    lo, hi = wilson(k, n)
    lat = [r["latency_s"] for r in records]
    fails = [r for r in records if not r["ok"]]
    elapsed = sum(run.get("elapsed_s") or 0 for run in runs)

    thermal = None
    if runs:
        busy = sum(run.get("busy_s") or 0 for run in runs)
        gap = sum(run.get("gap_s") or 0 for run in runs)
        thermal = {
            "max_junction_c": max((run.get("max_junction_c") or 0 for run in runs), default=0) or None,
            "max_edge_c": max((run.get("max_edge_c") or 0 for run in runs), default=0) or None,
            "max_power_w": max((run.get("max_power_w") or 0 for run in runs), default=0) or None,
            "pauses": sum(run.get("pauses") or 0 for run in runs),
            "paused_s": round(sum(run.get("paused_s") or 0 for run in runs), 1),
            "longest_pause_s": max((run.get("longest_pause_s") or 0 for run in runs), default=0),
            "samples": sum(run.get("samples") or 0 for run in runs),
            "busy_s": round(busy, 1), "gap_s": round(gap, 1),
            "actual_duty": busy / (busy + gap) if busy + gap else 0.0,
            "runs": len(runs),
        }

    summary = {
        "generated_at": meta["generated_at"], "adapter": meta["adapter"], "subfolder": meta["subfolder"],
        "split": meta["split"], "n": n, "ok": k, "accuracy": k / n if n else 0.0, "ci95": [lo, hi],
        "error_types": dict(errors),
        "by_category": {c: {"n": v[0], "ok": v[1], "acc": v[1] / v[0]} for c, v in by_cat.items()},
        "by_difficulty": {d: {"n": v[0], "ok": v[1], "acc": v[1] / v[0]} for d, v in by_diff.items()},
        "by_expected_type": {t: {"n": v[0], "ok": v[1], "acc": v[1] / v[0]} for t, v in by_type.items()},
        "by_n_expected_calls": {str(c): {"n": v[0], "ok": v[1], "acc": v[1] / v[0]}
                                for c, v in sorted(by_calls.items())},
        "args_keys": {key: {"n": arg_tot[key], "ok": arg_ok[key], "acc": arg_ok[key] / arg_tot[key]}
                      for key in arg_tot},
        "latency_s": {"mean": statistics.mean(lat) if lat else 0.0,
                      "median": statistics.median(lat) if lat else 0.0,
                      "p90": pctl(lat, 0.90), "max": max(lat) if lat else 0.0},
        "thermal": thermal, "elapsed_s": round(elapsed, 1), "aborted": aborted_reason,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    L: list[str] = []
    a = L.append
    a("# Evaluación del split de test — LFM2.5-350M + LoRA de domótica\n")
    a(f"Generado el {meta['generated_at']} · `{meta['adapter']}` (subcarpeta `{meta['subfolder']}`) · "
      f"split `{meta['split']}` · {n} ejemplos\n")
    if aborted_reason:
        a(f"\n> ⚠️ **Evaluación interrumpida:** {aborted_reason}. Los resultados cubren los {n} "
          f"ejemplos completados.\n")
    a("\n## 1. Resumen\n")
    a(md_table(["Métrica", "Valor"], [
        ["Ejemplos evaluados", n],
        ["Aciertos", k],
        ["**Precisión global**", f"**{pct(k, n)}**"],
        ["Intervalo de confianza 95 % (Wilson)", f"{100 * lo:.1f} % – {100 * hi:.1f} %"],
        ["Fallos", n - k],
        ["Tiempo total de cómputo", f"{elapsed / 60:.1f} min"],
        ["Duración media por ejemplo", f"{statistics.mean(lat):.2f} s" if lat else "—"],
        ["Hardware", meta["gpu"]],
        ["Adaptador", f"`{meta['adapter']}` / `{meta['subfolder']}`"],
    ]))
    a("\n## 2. Configuración y metodología\n")
    a(f"- Dataset: `{meta['data']}` (`{meta['data_file']}`), sha256 `{meta['data_sha'][:16]}…`")
    a(f"- Ejemplos del dataset: train {meta['n_train']} / val {meta['n_val']} / **test {meta['n_test']}**")
    a(f"- Decodificación **greedy** (`argmax`), `max_new_tokens = {meta['max_new_tokens']}`, "
      f"prefill en trozos de {meta['prefill_chunk']} tokens, un ejemplo cada vez.")
    a("- Métrica de acierto: `lfm_format.same_outcome` (la misma de `evaluate.py` y del entrenamiento): "
      "mismo multiconjunto de llamadas con nombre y argumentos normalizados; en los negativos basta "
      "con no llamar ninguna herramienta.")
    a("- El split de test **no se usó en entrenamiento**; la elección de checkpoint se hizo con "
      "`eval_loss` de validación, así que esta es una estimación honesta.")
    a(f"- Versiones: Python {meta['python']}, torch {meta['torch']}, transformers {meta['transformers']}, "
      f"peft {meta['peft']}, HIP {meta['hip']}.")
    a(f"- Código: commit `{meta['git']}`; comando exacto en `cmd.txt`; "
      f"procesos ejecutados: {len(runs)} (por reinicios del stack ROCm).")
    a("\n## 3. Resultados globales\n")
    a(md_table(["Tipo de respuesta esperada", "n", "Aciertos", "Precisión"], [
        [t, v[0], v[1], pct(v[1], v[0])] for t, v in sorted(by_type.items())]))
    a("\n## 4. Precisión por categoría\n")
    rows = []
    for c, (tot, ok) in sorted(by_cat.items(), key=lambda kv: (-kv[1][0], kv[0])):
        clo, chi = wilson(ok, tot)
        rows.append([c, tot, ok, pct(ok, tot), f"{100 * clo:.0f}–{100 * chi:.0f} %"])
    a(md_table(["Categoría", "n", "Aciertos", "Precisión", "IC 95 %"], rows))
    a("\n## 5. Precisión por dificultad\n")
    a(md_table(["Dificultad", "n", "Aciertos", "Precisión"], [
        [d, v[0], v[1], pct(v[1], v[0])] for d, v in sorted(by_diff.items())]))
    a("\n## 6. Precisión según el número de llamadas esperadas\n")
    a(md_table(["Llamadas esperadas", "n", "Aciertos", "Precisión"], [
        [c, v[0], v[1], pct(v[1], v[0])] for c, v in sorted(by_calls.items())]))
    a("\n## 7. Taxonomía de errores\n")
    a("Cada fallo se clasifica en una sola causa: error de parseo, falsa llamada (se esperaba texto "
      "y llamó), llamada omitida, herramienta equivocada, número de llamadas distinto o argumentos "
      "erróneos (mismo nombre de herramienta, valores distintos).\n")
    if errors:
        a(md_table(["Tipo", "n", "% de fallos"], [
            [t, c, pct(c, n - k)] for t, c in errors.most_common()]))
    else:
        a("Sin fallos: no hay errores que clasificar.\n")
    a("\n## 8. Precisión por argumento\n")
    a("Solo se cuentan argumentos de llamadas cuyo nombre de herramienta coincide con uno esperado.\n")
    a(md_table(["Argumento", "n", "Correctos", "Precisión"], [
        [key, arg_tot[key], arg_ok[key], pct(arg_ok[key], arg_tot[key])]
        for key in sorted(arg_tot, key=lambda x: -arg_tot[x])]))
    a("\n## 9. Errores por categoría\n")
    cats = [c for c in cat_errors if cat_errors[c]]
    if cats:
        a(md_table(["Categoría", "Fallos", "Tipos"], [
            [c, sum(cat_errors[c].values()),
             ", ".join(f"{t}: {v}" for t, v in cat_errors[c].most_common())]
            for c in sorted(cats, key=lambda c: -sum(cat_errors[c].values()))]))
    else:
        a("Ninguna categoría tiene fallos.\n")
    a("\n## 10. Rendimiento\n")
    a(md_table(["Métrica", "Valor"], [
        ["Prefill medio", f"{statistics.mean([r['prefill_s'] for r in records]):.2f} s"],
        ["Decodificación media", f"{statistics.mean([r['decode_s'] for r in records]):.2f} s"],
        ["Tokens de prompt (mediana)", f"{statistics.median([r['prompt_tokens'] for r in records]):.0f}"],
        ["Tokens generados (mediana)", f"{statistics.median([r['gen_tokens'] for r in records]):.0f}"],
        ["Latencia media / mediana / p90",
         f"{statistics.mean(lat):.2f} / {statistics.median(lat):.2f} / {pctl(lat, 0.9):.2f} s"],
        ["Ejemplos por minuto", f"{60 / statistics.mean(lat):.1f}"],
    ]))
    a("\n## 11. Control térmico\n")
    if not thermal:
        a("No se registró información térmica.\n")
    else:
        a("Lazo cerrado sobre la temperatura de la GPU: el prompt se procesa en trozos y la "
          "decodificación se frena token a token; antes de cada trozo se lee el sensor y, si el más "
          "caliente supera el umbral blando, se espera sin calcular hasta bajar del umbral de "
          "reanudación. Al alcanzar el umbral duro se aborta y se guarda lo hecho. Además se duerme "
          "entre trozos para no superar el ciclo de trabajo objetivo.\n")
        a(md_table(["Parámetro", "Valor"], [
            ["Sensor de los umbrales", meta["hot_sensor"]],
            ["Umbral blando (pausa)", f"{meta['soft']:.0f} °C"],
            ["Umbral de reanudación", f"{meta['resume']:.0f} °C"],
            ["Umbral duro (aborto)", f"{meta['hard']:.0f} °C"],
            ["Ciclo de trabajo objetivo", f"{100 * meta['duty']:.0f} %"],
            ["Temperatura máxima junction",
             f"{thermal['max_junction_c']:.0f} °C" if thermal["max_junction_c"] else "sin datos"],
            ["Temperatura máxima borde",
             f"{thermal['max_edge_c']:.0f} °C" if thermal["max_edge_c"] else "sin datos"],
            ["Potencia máxima observada",
             f"{thermal['max_power_w']:.0f} W" if thermal["max_power_w"] else "sin datos"],
            ["Pausas por temperatura", thermal["pauses"]],
            ["Tiempo total en pausa", f"{thermal['paused_s']:.0f} s"],
            ["Pausa más larga", f"{thermal['longest_pause_s']:.0f} s"],
            ["Muestras térmicas", thermal["samples"]],
            ["Ciclo de trabajo real", f"{100 * thermal['actual_duty']:.0f} %"],
        ]))
    a("\n## 12. Ejemplos de fallos\n")
    shown = 0
    for c in sorted({r["category"] for r in fails}):
        a(f"\n### {c}\n")
        for r in [x for x in fails if x["category"] == c][:3]:
            a(f"- **«{r['utterance']}»** — `{r['error_type']}`")
            a(f"  - esperado: `{json.dumps(r['expected'], ensure_ascii=False)}`")
            a(f"  - generado: `{r['raw_pred'].strip()[:300]}`")
            if r["arg_issues"]:
                a(f"  - diferencias: `{json.dumps(r['arg_issues'], ensure_ascii=False)[:300]}`")
            shown += 1
    if not shown:
        a("Sin fallos.\n")
    a("\n## 13. Artefactos\n")
    a("| Archivo | Contenido |\n|---|---|")
    a("| `predictions.jsonl` | una línea por ejemplo: esperado, generado, parseado, acierto y latencias |")
    a("| `failures.jsonl` | solo los fallos, con el detalle de argumentos |")
    a("| `summary.json` | métricas agregadas para reutilizar en la tesis |")
    a("| `thermal.csv` | temperatura, potencia y pausas durante la ejecución |")
    a("| `runs.jsonl` | estadísticas de cada proceso (reinicios incluidos) |")
    a("| `cmd.txt` | comando exacto y entorno de la ejecución |")
    a("\n## 14. Limitaciones\n")
    a("- Una sola ejecución greedy: no mide varianza entre muestras ni calibración de probabilidades.")
    a("- Se evalúa un único adaptador (el indicado arriba), sin comparar checkpoints intermedios.")
    a("- La temperatura se muestrea cada 0,5 s; un fallo de ventilador o de sensor queda fuera del "
      "alcance del control (para eso está el umbral duro con margen sobre el límite del chip).")
    a("- El acierto exige coincidencia exacta (normalizada) de argumentos: una llamada con un "
      "argumento distinto cuenta como fallo, aunque el resto sea correcto.")
    (out_dir / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return summary


# --------------------------------------------------------------------------- persistencia
def load_records(path: Path) -> list[dict]:
    """Lee las predicciones ya completadas, tolerando una última línea truncada."""
    if not path.exists():
        return []
    records, good_until = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
                good_until += 1
            except json.JSONDecodeError:
                break
    if good_until != len(records) or path.stat().st_size:
        valid = [json.dumps(r, ensure_ascii=False) for r in records]
        path.write_text("\n".join(valid) + ("\n" if valid else ""), encoding="utf-8")
    return records


def load_runs(path: Path) -> list[dict]:
    if not path.exists():
        return []
    runs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                runs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return runs


# --------------------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapter", default=DEFAULT_ADAPTER)
    p.add_argument("--subfolder", default="final", help="final | best | latest | checkpoints/checkpoint-N")
    p.add_argument("--base-model", default=DEFAULT_BASE)
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--data-file", default="chat_tools.jsonl")
    p.add_argument("--split", choices=["test", "val"], default="test")
    p.add_argument("--limit", type=int, default=None, help="solo los primeros N ejemplos")
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--prefill-chunk", type=int, default=128, help="tokens por trozo de prefill")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--out-dir", default=None)
    p.add_argument("--no-resume", action="store_true", help="ignora las predicciones ya guardadas")
    # control térmico
    p.add_argument("--max-junction", type=float, default=72.0, help="umbral blando: pausa (°C)")
    p.add_argument("--resume-junction", type=float, default=62.0, help="temperatura de reanudación (°C)")
    p.add_argument("--hard-junction", type=float, default=88.0, help="umbral duro: aborta (°C)")
    p.add_argument("--duty", type=float, default=0.20,
                   help="tope de ocupación media; el control de temperatura manda cuando es más estricto")
    p.add_argument("--min-gap", type=float, default=0.0, help="espera mínima extra por trozo (s)")
    p.add_argument("--poll", type=float, default=0.5, help="periodo de muestreo térmico (s)")
    p.add_argument("--max-cooldown", type=float, default=180.0, help="espera máxima enfriando (s)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    try:  # no perder el log si el stack revienta: stdout sin búfer de bloque
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir or f"eval/{args.split}_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cmd.txt").write_text(
        " ".join([sys.executable, *sys.argv]) + f"\n\nHF_HOME={os.environ.get('HF_HOME', '(sin definir)')}\n"
        f"CWD={os.getcwd()}\n", encoding="utf-8")

    rows = load_examples(args.data, args.data_file)
    train_rows, val_rows, test_rows = split_examples(rows)
    examples = val_rows if args.split == "val" else test_rows
    if args.limit:
        examples = examples[: args.limit]
    if not examples:
        sys.exit(f"[ERROR] el split '{args.split}' está vacío en ese dataset.")

    fingerprint = {"adapter": args.adapter, "subfolder": args.subfolder, "split": args.split,
                   "limit": args.limit, "max_new_tokens": args.max_new_tokens, "data": args.data}
    fp_path = out_dir / "run.json"
    pred_path = out_dir / "predictions.jsonl"
    if fp_path.exists() and not args.no_resume:
        previous = json.loads(fp_path.read_text(encoding="utf-8"))
        if previous != fingerprint:
            sys.exit(f"[ERROR] {out_dir} contiene una corrida con otros parámetros "
                     f"({previous}). Usa otro --out-dir o --no-resume.")
    fp_path.write_text(json.dumps(fingerprint, ensure_ascii=False, indent=2), encoding="utf-8")

    done = [] if args.no_resume else load_records(pred_path)
    if args.no_resume and pred_path.exists():
        pred_path.unlink()
    start_idx = len(done)
    print(f"Evaluando {len(examples)} ejemplos del split '{args.split}' con {args.adapter} "
          f"[{args.subfolder}]" + (f" — {start_idx} ya evaluados, reanudando en el {start_idx + 1}"
                                   if start_idx else ""))

    runs_path = out_dir / "runs.jsonl"
    write_partial = None
    if start_idx >= len(examples):
        print("[aviso] ya estaban evaluados todos los ejemplos; se regenera el reporte")
        guard = None
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            sys.exit("[ERROR] se pidió --device cuda pero torch.cuda.is_available() == False.")
        if args.device == "cuda" and not torch.cuda.is_bf16_supported():
            sys.exit("[ERROR] esta GPU no soporta bf16.")
        tok, model = load_model(args.base_model, args.adapter, args.subfolder, device)
        guard = ThermalGuard(args.max_junction, args.resume_junction, args.hard_junction, args.duty,
                             args.min_gap, args.poll, args.max_cooldown, out_dir / "thermal.csv", title=stamp)
        # Calentamiento con las MISMAS formas que la generación: la primera pasada compila los
        # kernels (MIOpen) durante segundos a plena potencia; mejor hacerlo una sola vez aquí,
        # medido y refrigerado, que dentro de un ejemplo.
        with torch.no_grad():
            for n_tok in (args.prefill_chunk, 1):
                t = time.time()
                warm = model(input_ids=torch.zeros((1, n_tok), dtype=torch.long, device=device),
                             use_cache=False)
                del warm
                s = guard._fresh(None)
                print(f"[calentamiento] forward de {n_tok} tokens en {time.time() - t:.1f} s; "
                      f"junction {guard._hot(s) if s else 0:.0f} °C", flush=True)
                if n_tok > 1:
                    time.sleep(2.0)  # deja bajar la temperatura antes de la vigilancia
        s0 = guard._fresh(None)
        if s0 is None:
            sys.exit("[ERROR] no se pudo leer la temperatura de la GPU; no se evalúa sin vigilancia "
                     "térmica.")
        print(f"[térmica] {guard.hot_sensor} {guard._hot(s0):.0f} °C al inicio; blando "
              f"{args.max_junction:.0f} °C, reanudar {args.resume_junction:.0f} °C, duro "
              f"{args.hard_junction:.0f} °C, ciclo {100 * args.duty:.0f} %", flush=True)
        guard.start()

        stop_ids = {tok.convert_tokens_to_ids(IM_END)}
        for extra in (tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>")):
            if extra is not None and extra >= 0:
                stop_ids.add(extra)

        aborted_reason = None
        t_start = time.time()
        pred_fh = open(pred_path, "a", encoding="utf-8")
        try:
            for i in range(start_idx, len(examples)):
                ex = examples[i]
                guard.before_work(i)
                meta_i = ex.get("meta", {}) or {}
                exp = expected_from_example(ex["messages"][-1])
                prompt = render_prompt(tok, ex["messages"], ex["tools"])
                t0 = time.time()
                raw, n_gen, prefill_s, decode_s, aborted_gen, n_prompt = greedy_generate(
                    model, tok, prompt, args.max_new_tokens, stop_ids, guard, i, args.prefill_chunk)
                latency = time.time() - t0
                if aborted_gen:
                    aborted_reason = guard.reason
                    break

                pred = parse_completion(raw)
                ok = same_outcome(pred, exp)
                err_type, issues = classify(pred, exp)
                if err_type == "ok" and not ok:
                    err_type = "otro"
                record = {
                    "index": i, "id": meta_i.get("id"), "category": meta_i.get("category", "?"),
                    "difficulty": meta_i.get("difficulty", "?"),
                    "expected_type": "no_tool" if exp["type"] == "no_tool" else "tool_calls",
                    "n_expected_calls": len(exp.get("calls", [])),
                    "utterance": next((m["content"] for m in ex["messages"] if m["role"] == "user"), ""),
                    "expected": exp, "pred": pred, "raw_pred": raw, "ok": ok,
                    "error_type": "ok" if ok else err_type, "arg_issues": issues,
                    "latency_s": latency, "prefill_s": prefill_s, "decode_s": decode_s,
                    "prompt_tokens": n_prompt, "gen_tokens": n_gen, "run": stamp,
                }
                pred_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                pred_fh.flush()
                os.fsync(pred_fh.fileno())
                done.append(record)

                if (i + 1) % 10 == 0 or i + 1 == len(examples):
                    acc = sum(1 for r in done if r["ok"]) / len(done)
                    eta = (time.time() - t_start) / (i + 1 - start_idx) * (len(examples) - i - 1) / 60
                    print(f"  {i + 1}/{len(examples)}  acierto {100 * acc:.1f}%  "
                          f"temp {guard.hot_now():.0f} °C  ETA {eta:.0f} min", flush=True)
        except ThermalAbort as exc:
            aborted_reason = str(exc)
            print(f"\n[térmica] evaluación detenida: {aborted_reason}", flush=True)
        except KeyboardInterrupt:
            aborted_reason = "interrumpida por el usuario (Ctrl+C)"
            print("\n[aviso] interrumpida; se guarda el reporte con lo completado", flush=True)
        finally:
            pred_fh.close()
            stats = guard.stats()
            guard.stop()
            with open(runs_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(stats, ensure_ascii=False) + "\n")
        if aborted_reason:
            write_partial = aborted_reason
        else:
            write_partial = None

    runs = load_runs(runs_path)
    if not done:
        sys.exit("[ERROR] no se completó ningún ejemplo.")

    with open(out_dir / "failures.jsonl", "w", encoding="utf-8") as f:
        for r in done:
            if not r["ok"]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "adapter": args.adapter, "subfolder": args.subfolder,
        "data": args.data, "data_file": args.data_file,
        "data_sha": sha256_of(resolve_path(args.data, args.data_file)),
        "split": args.split, "n_train": len(train_rows), "n_val": len(val_rows), "n_test": len(test_rows),
        "max_new_tokens": args.max_new_tokens, "prefill_chunk": args.prefill_chunk,
        "device": str(device),
        # preferimos lo que grabó la corrida: así regenerar el reporte no inicializa CUDA
        "gpu": next((r.get("gpu") for r in reversed(runs) if r.get("gpu")), None) or gpu_name_safe(),
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "peft": __import__("peft").__version__, "hip": torch.version.hip or "—",
        "git": git_rev(),
        "hot_sensor": guard.hot_sensor if guard else "junction",
        # los umbrales efectivos salen de la corrida guardada, no de los flags actuales
        "soft": (runs[-1].get("soft_c") if runs else None) or args.max_junction,
        "resume": (runs[-1].get("resume_c") if runs else None) or args.resume_junction,
        "hard": (runs[-1].get("hard_c") if runs else None) or args.hard_junction,
        "duty": (runs[-1].get("duty_target") if runs else None) or args.duty,
    }
    aborted = write_partial
    if aborted is None and runs and runs[-1].get("abort_reason"):
        aborted = runs[-1]["abort_reason"]
    summary = write_report(out_dir, meta, done, runs, aborted)

    n, k = summary["n"], summary["ok"]
    lo, hi = summary["ci95"]
    print(f"\nPRECISIÓN GLOBAL: {k}/{n} = {100 * k / n:.1f}%  (IC95 {100 * lo:.1f}–{100 * hi:.1f} %)")
    print("Por categoría:")
    for c, v in sorted(summary["by_category"].items(), key=lambda kv: -kv[1]["n"]):
        print(f"  {c:20s} {v['ok']:4d}/{v['n']:4d}  {100 * v['acc']:5.1f}%")
    t = summary["thermal"]
    if t:
        print(f"Térmica: máx junction {t['max_junction_c']} °C, máx borde {t['max_edge_c']} °C, "
              f"{t['pauses']} pausas ({t['paused_s']:.0f} s), ciclo real {100 * t['actual_duty']:.0f} %")
    print(f"\nReporte: {out_dir / 'report.md'}")
    print(f"Resumen JSON: {out_dir / 'summary.json'}")
    if aborted:
        sys.exit(EXIT_THERMAL)


if __name__ == "__main__":
    main()
