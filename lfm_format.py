"""
Formato de prompt/respuesta para LFM2.5-350M (tool calling de domótica).

ESTE MÓDULO ES UN CONTRATO: el cliente del asistente (sección 4.4 de la tesis) debe
importar `build_prompt_messages`, `render_prompt` y `parse_completion` desde aquí para
que entrenamiento e inferencia usen exactamente el mismo formato.

Decisiones:
  * El prompt se renderiza con `tokenizer.apply_chat_template(..., tools=...)`, es decir
    con la plantilla oficial de LFM2.5. El rol `developer` del dataset se mapea a `system`
    (la plantilla de LFM es ChatML con system/user/assistant/tool).
  * Las tools se pasan en el formato plano documentado por Liquid
    ({"name","description","parameters"}), no en el envoltorio OpenAI.
  * La respuesta se escribe en el formato nativo de LFM2.5 (llamadas Pythonic):
        <|tool_call_start|>[HassTurnOff(area="Sala", domain=["light"])]<|tool_call_end|><|im_end|>
    Los negativos son texto plano seguido de <|im_end|>.
"""
from __future__ import annotations

import ast
import json
from typing import Any

TOOL_CALL_START = "<|tool_call_start|>"
TOOL_CALL_END = "<|tool_call_end|>"
IM_END = "<|im_end|>"


# --------------------------------------------------------------------------- tools
def flatten_tools(tools: list[dict]) -> list[dict]:
    """OpenAI {"type":"function","function":{...}} -> {"name","description","parameters"}."""
    flat = []
    for t in tools:
        f = t["function"] if "function" in t else t
        flat.append({
            "name": f["name"],
            "description": f.get("description", ""),
            "parameters": f.get("parameters", {"type": "object", "properties": {}}),
        })
    return flat


# --------------------------------------------------------------------------- prompt
def build_prompt_messages(messages: list[dict]) -> list[dict]:
    """Mensajes previos a la respuesta del asistente, con developer -> system."""
    out = []
    for m in messages:
        if m["role"] == "assistant":
            break
        role = "system" if m["role"] == "developer" else m["role"]
        out.append({"role": role, "content": m["content"]})
    return out


def render_prompt(tokenizer, messages: list[dict], tools: list[dict]) -> str:
    """Texto del prompt (incluye <|im_start|>assistant\\n al final)."""
    return tokenizer.apply_chat_template(
        build_prompt_messages(messages),
        tools=flatten_tools(tools),
        add_generation_prompt=True,
        tokenize=False,
    )


# --------------------------------------------------------------------------- completion
def _py_literal(v: Any) -> str:
    # json.dumps produce literales válidos en Python para str/int/float/list/dict.
    return json.dumps(v, ensure_ascii=False)


def render_call(name: str, arguments: dict) -> str:
    args = ", ".join(f"{k}={_py_literal(v)}" for k, v in arguments.items())
    return f"{name}({args})"


def render_completion(assistant_msg: dict) -> str:
    """Texto que el modelo debe generar (incluye <|im_end|>)."""
    calls = assistant_msg.get("tool_calls") or []
    if calls:
        rendered = []
        for c in calls:
            fn = c["function"]
            args = fn["arguments"]
            if isinstance(args, str):  # por si viene como string JSON
                args = json.loads(args)
            rendered.append(render_call(fn["name"], args))
        text = f"{TOOL_CALL_START}[{', '.join(rendered)}]{TOOL_CALL_END}"
    else:
        text = (assistant_msg.get("content") or "").strip()
        if not text:
            raise ValueError("Ejemplo sin tool_calls y sin texto de respuesta")
    return text + IM_END


# --------------------------------------------------------------------------- parsing
def parse_completion(text: str) -> dict:
    """
    Inverso de render_completion. Devuelve:
      {"type":"tool_calls","calls":[{"name":..,"arguments":{..}}]}
      {"type":"no_tool","response": "..."}
      {"type":"parse_error","raw": text}
    """
    t = text.replace(IM_END, "").replace("<|endoftext|>", "").strip()
    if TOOL_CALL_START not in t:
        return {"type": "no_tool", "response": t}
    try:
        inner = t.split(TOOL_CALL_START, 1)[1].split(TOOL_CALL_END, 1)[0].strip()
        tree = ast.parse(inner, mode="eval").body
        if not isinstance(tree, ast.List):
            raise ValueError("no es una lista")
        calls = []
        for node in tree.elts:
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                raise ValueError("llamada inválida")
            args = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
            calls.append({"name": node.func.id, "arguments": args})
        return {"type": "tool_calls", "calls": calls}
    except Exception:
        return {"type": "parse_error", "raw": text}


# --------------------------------------------------------------------------- comparación
def _norm(v):
    if isinstance(v, str):
        return v.strip().casefold()
    if isinstance(v, (list, tuple)):
        return tuple(sorted(_norm(x) for x in v))
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def _call_key(c: dict):
    args = {k: _norm(v) for k, v in c["arguments"].items() if v is not None}
    return (c["name"], tuple(sorted(args.items(), key=lambda kv: kv[0])))


def expected_from_example(assistant_msg: dict) -> dict:
    calls = assistant_msg.get("tool_calls") or []
    if calls:
        out = []
        for c in calls:
            a = c["function"]["arguments"]
            out.append({"name": c["function"]["name"],
                        "arguments": json.loads(a) if isinstance(a, str) else a})
        return {"type": "tool_calls", "calls": out}
    return {"type": "no_tool", "response": assistant_msg.get("content", "")}


def same_outcome(pred: dict, exp: dict) -> bool:
    """Acierto: mismo multiconjunto de llamadas; en negativos basta con no llamar herramientas."""
    if exp["type"] == "no_tool":
        return pred["type"] == "no_tool"
    if pred["type"] != "tool_calls":
        return False
    return sorted(map(_call_key, pred["calls"]), key=repr) == sorted(map(_call_key, exp["calls"]), key=repr)
