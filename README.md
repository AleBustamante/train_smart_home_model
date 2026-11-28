# Entrenamiento LoRA de LFM2.5-350M para domótica (tool calling)

Archivos: `train.py` (entrenamiento), `lfm_format.py` (formato prompt/respuesta, **compartido con el cliente**),
`data_utils.py`, `hub_sync.py` (subida de checkpoints), `evaluate.py` (precisión real de tool calls),
`monitor.py` (ver el progreso desde tu PC), `run_training.sh` (lanzador), `requirements.txt`.

## 1. Repositorios en Hugging Face

1. **Modelo** (el que ya tienes, privado): recibirá el adaptador y los checkpoints.
2. **Dataset** (nuevo, privado, tipo *Dataset*): sube `chat_tools.jsonl` tal cual lo genera `assemble`
   (las tres particiones juntas; el script separa por `meta.split`). Súbelo como archivo, no lo conviertas
   a otro formato: las tools y los `arguments` tienen esquemas variables y el visor/`datasets` los deformaría.

## 2. Token de acceso limitado (la máquina del laboratorio no toca tu cuenta)

En <https://huggingface.co/settings/tokens> → **Create new token** → pestaña **Fine-grained**:

- En *Repositories permissions* añade **solo** tu repo de modelo y tu repo de dataset, y marca
  *Write access to contents/settings of selected repos* (da lectura y escritura sobre esos repos).
- **No marques nada más** (ni permisos de usuario, ni de organizaciones, ni *Inference*, ni crear repos).
- Copia el token (`hf_...`). Es el único dato sensible que llevas a esa máquina.

Con eso el token no puede ver ni modificar otros repos ni la configuración de tu cuenta. Límite a tener en cuenta:
el permiso de escritura incluye el repo de dataset (podría alterarlo). Si quieres evitarlo, deja el dataset
**público** (no necesita token para leerse) y da al token acceso solo al repo del modelo.
Los nombres exactos de las casillas pueden variar un poco con la interfaz de Hugging Face.
Cuando termines, **revoca el token** en la misma página.

## 3. Preparar la máquina del laboratorio (Linux)

```bash
# 1) Copia esta carpeta a la máquina y entra en ella
python3 -m venv .venv && source .venv/bin/activate

# 2) PyTorch con CUDA. Mira la versión de CUDA que admite el driver con `nvidia-smi` (arriba a la derecha)
#    y usa el comando de https://pytorch.org/get-started/locally/ para esa versión. Ejemplo genérico:
pip install torch
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # debe decir True y la 3060

# 3) Token SOLO en un archivo local, nunca con `huggingface-cli login`
echo "hf_xxxxxxxxxxxxxxxx" > .hf_token && chmod 600 .hf_token

# 4) Edita DATA_REPO y MODEL_REPO en run_training.sh
```

`run_training.sh` define `HF_HOME` dentro de la carpeta del proyecto, así la caché y el token quedan en un solo
lugar que puedes borrar al terminar (`rm -rf .hf_home .hf_token`).

## 4. Verificar antes de dejarlo solo (10 minutos que valen la pena)

```bash
export HF_HOME=$PWD/.hf_home
# a) ¿La plantilla de chat de LFM2.5 incluye las tools y el formato es el esperado? (no entrena)
python train.py --data TU_USUARIO/domotica-dataset --inspect
# b) Prueba corta de extremo a extremo, en una carpeta aparte y SIN Hub:
HF_TOKEN=$(cat .hf_token) python train.py --data TU_USUARIO/domotica-dataset --output-dir runs/smoke \
    --max-train-samples 64 --epochs 1 --save-steps 2 --eval-steps 2
```

En el paso (a) revisa que el prompt muestre la lista de tools y que la respuesta tenga la forma
`<|tool_call_start|>[HassTurnOn(area="Jardín", domain=["light"])]<|tool_call_end|>`.
Al arrancar el entrenamiento real, el script sube `code/` al repo del modelo; si el token no tiene permisos
**aborta en ese momento**, no horas después.

## 5. Lanzar y dejarlo

```bash
tmux new -s train          # (o: nohup ./run_training.sh > logs/nohup.out 2>&1 &)
./run_training.sh
# separar: Ctrl+B y luego D
```

Parámetros por defecto: LoRA r=64/α=128, lr 2e-4 coseno, 3 épocas, batch efectivo 16 (2 × 8), bf16,
guardado y evaluación cada 100 pasos. Si hay *out of memory*: `./run_training.sh --batch-size 1 --grad-accum 16`.
Cualquier argumento extra de `train.py` se puede pasar al final del comando.

**Si la máquina se reinicia:** relanza el mismo comando; continúa desde el último checkpoint local.
**Si cambias de máquina** (o se borró la carpeta): `./run_training.sh --resume hub` descarga `resume/` del repo y continúa.

## 6. Qué aparece en tu repo de modelo

| Carpeta | Contenido |
|---|---|
| `latest/` | Adaptador del último guardado (se sobrescribe) |
| `best/` | Adaptador con menor `eval_loss` hasta el momento |
| `checkpoints/checkpoint-N/` | Historial: adaptador + `trainer_state.json` de cada guardado |
| `resume/` | Checkpoint completo (optimizador, scheduler) para reanudar |
| `final/` | Adaptador al terminar |
| `code/` | Código y configuración exactos del entrenamiento |

Si una subida falla por red, el entrenamiento continúa y reintenta en el siguiente guardado.

## 7. Trabajar con el modelo mientras entrena (en tu PC)

```bash
python monitor.py TU_USUARIO/lfm25-350m-domotica-lora          # pasos, pérdidas, mejor paso
python evaluate.py --adapter TU_USUARIO/lfm25-350m-domotica-lora --subfolder latest \
       --data TU_USUARIO/domotica-dataset --split val          # precisión real de tool calls, por categoría
```

Uso desde código (el formato debe ser **idéntico** al del entrenamiento, por eso se importa `lfm_format.py`):

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from lfm_format import render_prompt, parse_completion

tok = AutoTokenizer.from_pretrained("LiquidAI/LFM2.5-350M")
model = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM2.5-350M", dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, "TU_USUARIO/lfm25-350m-domotica-lora", subfolder="latest").merge_and_unload()

prompt = render_prompt(tok, messages, tools)   # messages: developer + user; tools: contenido de tools.json
ids = tok(prompt, add_special_tokens=False, return_tensors="pt")
out = model.generate(**ids, max_new_tokens=256, do_sample=False, eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
result = parse_completion(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=False))
# {"type": "tool_calls", "calls": [{"name": ..., "arguments": {...}}]}  |  {"type": "no_tool", "response": "..."}
```

## Notas

- Cada ejemplo lleva ~3.000 tokens de tools (catálogo fijo) + ~600–1.000 de contexto del hogar; la pérdida
  solo se calcula sobre la respuesta. Mide los primeros pasos para estimar el tiempo total.
- El `test` nunca se usa en entrenamiento; evalúalo una sola vez al final.
- Almacenamiento: cada guardado sube ~0,3 GB (adaptador + optimizador). Con el repo privado, vigila tu cuota.
