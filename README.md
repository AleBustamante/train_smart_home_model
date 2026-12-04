# Entrenamiento LoRA de LFM2.5-350M para domótica (tool calling)

Archivos: `train.py` (entrenamiento), `lfm_format.py` (formato prompt/respuesta, **compartido con el cliente**),
`data_utils.py`, `hub_sync.py` (subida de checkpoints), `evaluate.py` (precisión real de tool calls),
`monitor.py` (ver el progreso desde tu PC), `run_training.sh` (lanzador), `infer.py` (probar el modelo en la
terminal), `requirements.txt`.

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

## 8. Probar el modelo ya entrenado en la terminal (sin servidor)

El repo del modelo y el del dataset son públicos, así que **no hace falta token** para probarlo. Si quieres
quitar el aviso `unauthenticated requests` del Hub, guarda tu token en `.hf_token` (está en `.gitignore`)
o expórtalo con `export HF_TOKEN=hf_...`; `infer.py` lo usa para todas las descargas.

```bash
uv venv --system-site-packages .venv          # reutiliza el torch que ya tengas instalado
uv pip install --python .venv/bin/python --no-deps transformers peft accelerate safetensors tokenizers packaging
source .venv/bin/activate

export HF_HOME=$PWD/.hf_home                  # caché de modelos y dataset en esta carpeta
python infer.py                               # un ejemplo del split de test, comparado con lo esperado
python infer.py --example 7                   # ese ejemplo concreto
python infer.py --message "enciende las luces del salón"   # tu frase, con el contexto de un ejemplo
python infer.py -i                            # interactivo: escribes y ves la tool call (con prefijo cacheado)
python infer.py --subfolder best              # otro checkpoint (final | best | latest | checkpoints/checkpoint-N)
python infer.py --quantize int8                # CPU más rápido (cuantización dinámica de los Linear)
python infer.py --prefix-cache on --message "enciende las luces del salón"   # forzar el caché de prefijo
```

El script (`infer.py`) carga `LiquidAI/LFM2.5-350M`, aplica el adaptador y genera con el mismo
`render_prompt` de `lfm_format.py`, así que el prompt es idéntico al del entrenamiento.

Notas:

- **El contexto importa**: las tools (catálogo de Home Assistant) y el contexto del hogar van en el prompt.
  Por eso los ejemplos y `--message` usan el `system` + `tools` de un ejemplo del dataset. Si quieres probar tu
  propio catálogo, pasa tu propio `system` y `tools` a `render_prompt`.
- **Dispositivo**: por defecto CPU (`--device cpu`), que funciona en cualquier equipo. En la máquina del
  laboratorio con la RTX 3060 usa `--device cuda`. En CPU, bf16 es más lento que fp32 (Zen3 no tiene BF16 nativo).
- **Lentitud aparente**: el `tok/s` global mezclaba prefill y decodificación. Con 8 hilos en un Ryzen 9 5900HX
  y un prompt de ~3.100–3.400 tokens, medido con `infer.py`:

  | modo | prefill | decodificación | total (1 consulta) |
  |---|---|---|---|
  | fp32 | ~300 tok/s (≈9–11 s) | ~7 tok/s | ~11 s |
  | `--quantize int8` | ~500–620 tok/s (≈5–7 s) | ~12 tok/s | ~6–7 s |

  Es decir, ~80 % del tiempo es **prefill** del catálogo de tools + contexto del hogar, no la generación
  (que solo produce ~20 tokens). Con `--threads 8` (núcleos físicos, el valor por defecto) es más rápido que
  con 16 (SMT).
- **Prefijo cacheado (lo que de verdad acelera)**: el `system` + las 25 tools + la plantilla son ~3.350 tokens
  idénticos en todas las consultas. `infer.py` los codifica **una sola vez** (`--prefix-cache auto|on|off`;
  `auto` = activado en modo `-i`) y guarda la caché de atención y de convolución; cada frase clona esa caché y
  procesa solo sus ~15–20 tokens. Medido en fp32:

  | | prefill por consulta | total por consulta |
  |---|---|---|
  | sin caché (`--prefix-cache off`) | 7,8 s (3.375 tokens) | ~9,6 s |
  | con caché, 1.ª consulta | 8,5 s (solo el prefijo) | ~10,6 s |
  | con caché, siguientes | **0,3 s** (solo ~15–20 tokens) | **~2,5–3 s** |
  | con caché + `--quantize int8` | 0,1 s + ~4 s de cuantización al cargar | **~1 s** |

  La salida es idéntica a la de sin caché (se verifica con `ACIERTO`/`FALLO`). El precio es la memoria de la
  caché del prefijo: ~80 MB en fp32 (6 capas de atención × 8 cabezas KV × 3.355 tokens, más el estado de las
  convoluciones), y se clona una vez por consulta. Si cada consulta usa un catálogo de tools distinto, el caché
  no sirve: hay que reconstruirlo.
- **Segfault con ROCm/gfx1031 (RX 6800M)**: `peft` carga el adaptador con `safe_load_file(..., device="cuda")`
  en cuanto `torch.cuda.is_available()` es `True`, aunque el modelo esté en CPU; ese `hipMemcpy` revienta de
  forma intermitente. `infer.py` oculta las GPUs (`CUDA_VISIBLE_DEVICES=""`, `HIP_VISIBLE_DEVICES=""`) antes
  de importar torch cuando el dispositivo es `cpu`, así que ya no toca HIP.
- Hace falta `transformers` reciente (LFM2.5 usa su propia arquitectura); el script sirve con 4.57 y con 5.x.

## Notas

- Cada ejemplo lleva ~3.000 tokens de tools (catálogo fijo) + ~600–1.000 de contexto del hogar; la pérdida
  solo se calcula sobre la respuesta. Mide los primeros pasos para estimar el tiempo total.
- El `test` nunca se usa en entrenamiento; evalúalo una sola vez al final.
- Almacenamiento: cada guardado sube ~0,3 GB (adaptador + optimizador). Con el repo privado, vigila tu cuota.
