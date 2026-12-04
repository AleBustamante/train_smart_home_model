# Evaluación del split de test — LFM2.5-350M + LoRA de domótica

Generado el 2026-12-01T17:06:25 · `alejandro-bustamante/LFM2.5-350M-finetuned-smart-home` (subcarpeta `final`) · split `test` · 1182 ejemplos


## 1. Resumen

| Métrica | Valor |
|---|---|
| Ejemplos evaluados | 1182 |
| Aciertos | 1131 |
| **Precisión global** | **95.7%** |
| Intervalo de confianza 95 % (Wilson) | 94.4 % – 96.7 % |
| Fallos | 51 |
| Tiempo total | 31.5 min |
| Duración media por ejemplo | 1.60 s |
| Hardware | Tesla T4 (cuda, torch.bfloat16) |
| Adaptador | `alejandro-bustamante/LFM2.5-350M-finetuned-smart-home` / `final` |

## 2. Configuración y metodología

- Dataset: `alejandro-bustamante/LFM2.5-350M-finetuned-smart-home-dataset` (`chat_tools.jsonl`), sha256 `ef185a65a1920e5b…`
- Ejemplos del dataset: train 7436 / val 491 / **test 1182**
- Decodificación **greedy** (`argmax`), `max_new_tokens = 96`, un ejemplo cada vez.
- Métrica de acierto: `lfm_format.same_outcome` (la misma de `evaluate.py` y del entrenamiento): mismo multiconjunto de llamadas con nombre y argumentos normalizados; en los negativos basta con no llamar ninguna herramienta.
- El split de test **no se usó en entrenamiento**; la elección de checkpoint se hizo con `eval_loss` de validación, así que esta es una estimación honesta.
- Versiones: Python 3.13.16, torch 2.14.1+cu130, transformers 5.24.1, peft 0.22.0.

## 3. Resultados globales

| Tipo de respuesta esperada | n | Aciertos | Precisión |
|---|---|---|---|
| no_tool | 156 | 154 | 98.7% |
| tool_calls | 1026 | 977 | 95.2% |

## 4. Precisión por categoría

| Categoría | n | Aciertos | Precisión | IC 95 % |
|---|---|---|---|---|
| timer | 169 | 163 | 96.4% | 92–98 % |
| light_onoff | 125 | 125 | 100.0% | 97–100 % |
| list | 99 | 99 | 100.0% | 96–100 % |
| state_query | 95 | 91 | 95.8% | 90–98 % |
| light_set | 94 | 93 | 98.9% | 94–100 % |
| compound | 84 | 74 | 88.1% | 79–93 % |
| cover_onoff | 64 | 58 | 90.6% | 81–96 % |
| info | 59 | 59 | 100.0% | 94–100 % |
| neg_nonexistent | 52 | 52 | 100.0% | 93–100 % |
| cover_position | 42 | 40 | 95.2% | 84–99 % |
| switch_onoff | 42 | 37 | 88.1% | 75–95 % |
| climate_temp | 41 | 39 | 95.1% | 84–99 % |
| neg_ambiguous | 40 | 39 | 97.5% | 87–100 % |
| climate_onoff | 32 | 31 | 96.9% | 84–99 % |
| fan_speed | 32 | 29 | 90.6% | 76–97 % |
| neg_oos | 32 | 32 | 100.0% | 89–100 % |
| neg_unsupported | 32 | 31 | 96.9% | 84–99 % |
| fan_onoff | 31 | 27 | 87.1% | 71–95 % |
| climate_fanmode | 17 | 12 | 70.6% | 47–87 % |

## 5. Precisión por dificultad

| Dificultad | n | Aciertos | Precisión |
|---|---|---|---|
| easy | 502 | 482 | 96.0% |
| hard | 566 | 536 | 94.7% |
| medium | 114 | 113 | 99.1% |

## 6. Precisión según el número de llamadas esperadas

| Llamadas esperadas | n | Aciertos | Precisión |
|---|---|---|---|
| 0 | 156 | 154 | 98.7% |
| 1 | 942 | 903 | 95.9% |
| 2 | 78 | 69 | 88.5% |
| 3 | 6 | 5 | 83.3% |

## 7. Taxonomía de errores

Cada fallo se clasifica en una sola causa: error de parseo, falsa llamada (se esperaba texto y llamó), llamada omitida, herramienta equivocada, número de llamadas distinto o argumentos erróneos (mismo nombre de herramienta, valores distintos).

| Tipo | n | % de fallos |
|---|---|---|
| argumentos_erroneos | 36 | 70.6% |
| herramienta_erronea | 7 | 13.7% |
| llamada_omitida | 5 | 9.8% |
| falsa_llamada | 2 | 3.9% |
| llamadas_de_mas_o_de_menos | 1 | 2.0% |

## 8. Precisión por argumento

Solo se cuentan argumentos de llamadas cuyo nombre de herramienta coincide con uno esperado.

| Argumento | n | Correctos | Precisión |
|---|---|---|---|
| name | 629 | 612 | 97.3% |
| domain | 625 | 623 | 99.7% |
| area | 396 | 381 | 96.2% |
| item | 118 | 118 | 100.0% |
| temperature | 69 | 69 | 100.0% |
| state | 64 | 64 | 100.0% |
| brightness | 57 | 57 | 100.0% |
| position | 54 | 54 | 100.0% |
| device_class | 52 | 49 | 94.2% |
| minutes | 51 | 50 | 98.0% |
| percentage | 40 | 40 | 100.0% |
| color | 36 | 36 | 100.0% |
| seconds | 14 | 14 | 100.0% |
| fan_mode | 14 | 14 | 100.0% |
| start_minutes | 13 | 13 | 100.0% |
| hours | 12 | 12 | 100.0% |
| start_hours | 5 | 5 | 100.0% |
| start_seconds | 4 | 4 | 100.0% |

## 9. Errores por categoría

| Categoría | Fallos | Tipos |
|---|---|---|
| compound | 10 | argumentos_erroneos: 9, llamadas_de_mas_o_de_menos: 1 |
| cover_onoff | 6 | llamada_omitida: 4, argumentos_erroneos: 2 |
| timer | 6 | argumentos_erroneos: 4, herramienta_erronea: 2 |
| switch_onoff | 5 | argumentos_erroneos: 5 |
| climate_fanmode | 5 | herramienta_erronea: 3, argumentos_erroneos: 2 |
| fan_onoff | 4 | argumentos_erroneos: 3, llamada_omitida: 1 |
| state_query | 4 | argumentos_erroneos: 3, herramienta_erronea: 1 |
| fan_speed | 3 | argumentos_erroneos: 3 |
| cover_position | 2 | argumentos_erroneos: 2 |
| climate_temp | 2 | argumentos_erroneos: 2 |
| light_set | 1 | argumentos_erroneos: 1 |
| neg_unsupported | 1 | falsa_llamada: 1 |
| climate_onoff | 1 | herramienta_erronea: 1 |
| neg_ambiguous | 1 | falsa_llamada: 1 |

## 10. Rendimiento

| Métrica | Valor |
|---|---|
| Latencia media | 1.60 s |
| Latencia mediana | 1.58 s |
| Latencia p90 | 1.86 s |
| Tokens de prompt (mediana) | 3304 |
| Tokens generados (mediana) | 22 |
| Ejemplos por minuto | 37.5 |
| Tiempo total | 31.5 min |

## 11. Ejemplos de fallos


### climate_fanmode

- **«split vestidor ventilador bajo»** — `herramienta_erronea`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassClimateSetFanMode", "arguments": {"name": "Split", "area": "Vestidor", "fan_mode": "low"}}]}`
  - generado: `<|tool_call_start|>[HassTurnOff(name="Ventilador", domain=["fan"]), HassFanSetSpeed(area="Vestidor", percentage=33)]<|tool_call_end|>`
- **«ajusta el ventilador del aire en medio por favor»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassClimateSetFanMode", "arguments": {"area": "Escritorio", "fan_mode": "medium"}}]}`
  - generado: `<|tool_call_start|>[HassClimateSetFanMode(name="Aire del vestidor", fan_mode="medium")]<|tool_call_end|>`
  - diferencias: `[{"key": "area", "problem": "falta", "expected": "Escritorio"}, {"key": "name", "problem": "sobra", "got": "Aire del vestidor"}]`
- **«pon el ventilador del split del patio en medio»** — `herramienta_erronea`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassClimateSetFanMode", "arguments": {"name": "Split", "area": "Patio", "fan_mode": "medium"}}]}`
  - generado: `<|tool_call_start|>[HassFanSetSpeed(name="Ventilador del split", area="Patio", percentage=66)]<|tool_call_end|>`

### climate_onoff

- **«oye por favor el split de la oficina»** — `herramienta_erronea`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassTurnOn", "arguments": {"name": "Split", "domain": ["climate"]}}]}`
  - generado: `<|tool_call_start|>[HassTurnOff(name="Split", domain=["climate"])]<|tool_call_end|>`

### climate_temp

- **«quiero dejar el aire a 23 grados por favor»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassClimateSetTemperature", "arguments": {"area": "Escritorio", "temperature": 23}}]}`
  - generado: `<|tool_call_start|>[HassClimateSetTemperature(name="Aire acondicionado", temperature=23)]<|tool_call_end|>`
  - diferencias: `[{"key": "area", "problem": "falta", "expected": "Escritorio"}, {"key": "name", "problem": "sobra", "got": "Aire acondicionado"}]`
- **«podrías configurar el split de la despensa en 20 grados por favor»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassClimateSetTemperature", "arguments": {"name": "Split", "temperature": 20}}]}`
  - generado: `<|tool_call_start|>[HassClimateSetTemperature(name="Cortina", area="Despensa", temperature=20)]<|tool_call_end|>`
  - diferencias: `[{"key": "name", "problem": "valor", "expected": "Split", "got": "Cortina"}, {"key": "area", "problem": "sobra", "got": "Despensa"}]`

### compound

- **«Abrir cortina y encender luz del techo»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassTurnOn", "arguments": {"area": "Balcón", "domain": ["cover"], "device_class": ["curtain"]}}, {"name": "HassTurnOn", "arguments": {"name": "Luz del techo", "domain": ["light"]}}]}`
  - generado: `<|tool_call_start|>[HassTurnOn(name="Cortina", domain=["cover"]), HassTurnOn(name="Luz del techo", domain=["light"])]<|tool_call_end|>`
  - diferencias: `[{"key": "area", "problem": "falta", "expected": "Balcón"}, {"key": "device_class", "problem": "falta", "expected": ["curtain"]}, {"key": "name", "problem": "sobra", "got": "Cortina"}]`
- **«Cambia la luz del plafón de la sala a temperatura neutra de 4000 K y apaga el ventilador.»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassLightSet", "arguments": {"name": "Plafón", "area": "Sala", "domain": ["light"], "temperature": 4000}}, {"name": "HassTurnOff", "arguments": {"area": "Despensa", "domain": ["fan"]}}]}`
  - generado: `<|tool_call_start|>[HassLightSet(name="Plafón", area="Sala", domain=["light"], temperature=4000), HassTurnOff(name="Ventilador", area="Despensa", domain=["fan"])]<|tool_call_end|>`
  - diferencias: `[{"key": "name", "problem": "sobra", "got": "Ventilador"}]`
- **«está entrando mucha luz cierra todas las cortinas del patio y sube el brillo de la luz al 100 %»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassTurnOff", "arguments": {"area": "Patio", "domain": ["cover"], "device_class": ["curtain"]}}, {"name": "HassLightSet", "arguments": {"area": "Baño de visitas", "domain": ["light"], "brightness": 100}}]}`
  - generado: `<|tool_call_start|>[HassTurnOff(area="Patio", domain=["cover"], device_class=["curtain"]), HassLightSet(area="Baño", domain=["light"], brightness=100)]<|tool_call_end|>`
  - diferencias: `[{"key": "area", "problem": "valor", "expected": "Baño de visitas", "got": "Baño"}]`

### cover_onoff

- **«Abre la cortina porfa que quiero que entre un poco de luz»** — `llamada_omitida`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassTurnOn", "arguments": {"area": "Entrada", "domain": ["cover"], "device_class": ["curtain"]}}]}`
  - generado: `Hay más de una «Cortina», en Sala y Entrada. ¿Cuál quieres?`
- **«baja la cortina de una vez que entra mucho sol»** — `llamada_omitida`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassTurnOff", "arguments": {"area": "Sala", "domain": ["cover"], "device_class": ["curtain"]}}]}`
  - generado: `Hay más de una «Cortina», en Quincho y Sala. ¿Cuál quieres?`
- **«puedo subir la persiana»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassTurnOn", "arguments": {"name": "Persiana del comedor", "domain": ["cover"]}}]}`
  - generado: `<|tool_call_start|>[HassTurnOn(area="Garaje", domain=["cover"], device_class=["blind"])]<|tool_call_end|>`
  - diferencias: `[{"key": "name", "problem": "falta", "expected": "Persiana del comedor"}, {"key": "device_class", "problem": "sobra", "got": ["blind"]}, {"key": "area", "problem": "sobra", "got": "Garaje"}]`

### cover_position

- **«quiero que dejes la cortina abierta al veinticinco por ciento»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassSetPosition", "arguments": {"area": "Patio", "domain": ["cover"], "device_class": ["curtain"], "position": 25}}]}`
  - generado: `<|tool_call_start|>[HassSetPosition(name="Cortina", domain=["cover"], position=25)]<|tool_call_end|>`
  - diferencias: `[{"key": "area", "problem": "falta", "expected": "Patio"}, {"key": "device_class", "problem": "falta", "expected": ["curtain"]}, {"key": "name", "problem": "sobra", "got": "Cortina"}]`
- **«por favor deja la cortina derecha al cuarenta por ciento»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassSetPosition", "arguments": {"name": "Cortina derecha", "domain": ["cover"], "position": 40}}]}`
  - generado: `<|tool_call_start|>[HassSetPosition(name="Cortina de la entrada", domain=["cover"], position=40)]<|tool_call_end|>`
  - diferencias: `[{"key": "name", "problem": "valor", "expected": "Cortina derecha", "got": "Cortina de la entrada"}]`

### fan_onoff

- **«Quiero activar el Ventilador.»** — `llamada_omitida`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassTurnOn", "arguments": {"name": "Ventilador", "domain": ["fan"]}}]}`
  - generado: `Hay más de una «Ventilador», en Cocina, Terra y Escritorio. ¿Cuál quieres?`
- **«que calor pon el ventilador porfa»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassTurnOn", "arguments": {"area": "Pasillo", "domain": ["fan"]}}]}`
  - generado: `<|tool_call_start|>[HassTurnOn(name="Ventilador del pasillo", domain=["fan"])]<|tool_call_end|>`
  - diferencias: `[{"key": "area", "problem": "falta", "expected": "Pasillo"}, {"key": "name", "problem": "sobra", "got": "Ventilador del pasillo"}]`
- **«ya pues hace un rato que esta prendido y no aguanto el ruido no lo puedes desactivar de una vez»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassTurnOff", "arguments": {"area": "Dormitorio de Andrés", "domain": ["fan"]}}]}`
  - generado: `<|tool_call_start|>[HassTurnOff(area="Dormitorio de Andrés", domain=["light"])]<|tool_call_end|>`
  - diferencias: `[{"key": "domain", "problem": "valor", "expected": ["fan"], "got": ["light"]}]`

### fan_speed

- **«Ventilador garaje velocidad cuarenta por ciento»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassFanSetSpeed", "arguments": {"name": "Ventilador", "percentage": 40}}]}`
  - generado: `<|tool_call_start|>[HassFanSetSpeed(name="Ventilador", area="Garaje", percentage=40)]<|tool_call_end|>`
  - diferencias: `[{"key": "area", "problem": "sobra", "got": "Garaje"}]`
- **«ajustá el ventilador de la despensa al 40 %»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassFanSetSpeed", "arguments": {"name": "Ventilador", "area": "Despensa", "percentage": 40}}]}`
  - generado: `<|tool_call_start|>[HassFanSetSpeed(name="Ventilador de la despensa", percentage=40)]<|tool_call_end|>`
  - diferencias: `[{"key": "name", "problem": "valor", "expected": "Ventilador", "got": "Ventilador de la despensa"}, {"key": "area", "problem": "falta", "expected": "Despensa"}]`
- **«ok hace calor acá pon el ventilador al 50 %»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassFanSetSpeed", "arguments": {"name": "Ventilador", "percentage": 50}}]}`
  - generado: `<|tool_call_start|>[HassFanSetSpeed(area="Entrada", percentage=50)]<|tool_call_end|>`
  - diferencias: `[{"key": "name", "problem": "falta", "expected": "Ventilador"}, {"key": "area", "problem": "sobra", "got": "Entrada"}]`

### light_set

- **«luces del patio poné fucsia pues»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassLightSet", "arguments": {"name": "Luces led", "domain": ["light"], "color": "magenta"}}]}`
  - generado: `<|tool_call_start|>[HassLightSet(area="Patio", domain=["light"], color="magenta")]<|tool_call_end|>`
  - diferencias: `[{"key": "name", "problem": "falta", "expected": "Luces led"}, {"key": "area", "problem": "sobra", "got": "Patio"}]`

### neg_ambiguous

- **«prende el ventilador de pie que esta en mi cuarto porfa»** — `falsa_llamada`
  - esperado: `{"type": "no_tool", "response": "Hay más de una «Ventilador de pie», en Despensa y Patio. ¿Cuál quieres?"}`
  - generado: `<|tool_call_start|>[HassTurnOn(name="Ventilador de pie", area="Cuarto", domain=["fan"])]<|tool_call_end|>`

### neg_unsupported

- **«prende la tele que quiero ver mis caricaturas favoritas»** — `falsa_llamada`
  - esperado: `{"type": "no_tool", "response": "Todavía no puedo controlar ese tipo de dispositivo."}`
  - generado: `<|tool_call_start|>[HassTurnOn(name="Enchufe de la tele", domain=["switch"])]<|tool_call_end|>`

### state_query

- **«me dices cuanto hay en el aire del cuarto por favor»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassClimateGetTemperature", "arguments": {"name": "Climatizador"}}]}`
  - generado: `<|tool_call_start|>[HassClimateGetTemperature(name="Aire del cuarto")]<|tool_call_end|>`
  - diferencias: `[{"key": "name", "problem": "valor", "expected": "Climatizador", "got": "Aire del cuarto"}]`
- **«split dormitorio temperatura cuánto»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassClimateGetTemperature", "arguments": {"name": "Split"}}]}`
  - generado: `<|tool_call_start|>[HassClimateGetTemperature(area="Dormitorio")]<|tool_call_end|>`
  - diferencias: `[{"key": "name", "problem": "falta", "expected": "Split"}, {"key": "area", "problem": "sobra", "got": "Dormitorio"}]`
- **«oye el mmm split está cuánto»** — `herramienta_erronea`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassClimateGetTemperature", "arguments": {"name": "Split"}}]}`
  - generado: `<|tool_call_start|>[HassGetState(name="Split", domain=["climate"], state="split")]<|tool_call_end|>`

### switch_onoff

- **«Pon el enchufe, porfa.»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassTurnOn", "arguments": {"area": "Lavandería", "domain": ["switch"]}}]}`
  - generado: `<|tool_call_start|>[HassTurnOn(name="Enchufe de la cafetera", domain=["switch"])]<|tool_call_end|>`
  - diferencias: `[{"key": "area", "problem": "falta", "expected": "Lavandería"}, {"key": "name", "problem": "sobra", "got": "Enchufe de la cafetera"}]`
- **«desconecta el enchufe»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassTurnOff", "arguments": {"area": "Lavandería", "domain": ["switch"]}}]}`
  - generado: `<|tool_call_start|>[HassTurnOff(name="Enchufe de la lavandería", domain=["switch"])]<|tool_call_end|>`
  - diferencias: `[{"key": "area", "problem": "falta", "expected": "Lavandería"}, {"key": "name", "problem": "sobra", "got": "Enchufe de la lavandería"}]`
- **«Poné el calefón.»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassTurnOn", "arguments": {"name": "Interruptor del calefón", "domain": ["switch"]}}]}`
  - generado: `<|tool_call_start|>[HassTurnOn(name="Tareas", domain=["cover"], device_class=["heat"])]<|tool_call_end|>`
  - diferencias: `[{"key": "name", "problem": "valor", "expected": "Interruptor del calefón", "got": "Tareas"}, {"key": "domain", "problem": "valor", "expected": ["switch"], "got": ["cover"]}, {"key": "device_class", "problem": "sobra", "got": ["heat"]}]`

### timer

- **«al temporizador de treinta minutos regalame dos minutos mas por favor»** — `herramienta_erronea`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassIncreaseTimer", "arguments": {"minutes": 2, "start_minutes": 30}}]}`
  - generado: `<|tool_call_start|>[HassDecreaseTimer(minutes=2, start_minutes=30)]<|tool_call_end|>`
- **«Estaba ayudando a mi mamá y dejé el temporizador en pausa, hacelo correr de nuevo nomás»** — `herramienta_erronea`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassUnpauseTimer", "arguments": {}}]}`
  - generado: `<|tool_call_start|>[HassPauseTimer()]<|tool_call_end|>`
- **«cuánto queda para el temporizador del estudio»** — `argumentos_erroneos`
  - esperado: `{"type": "tool_calls", "calls": [{"name": "HassTimerStatus", "arguments": {"name": "estudio"}}]}`
  - generado: `<|tool_call_start|>[HassTimerStatus(area="Estudio")]<|tool_call_end|>`
  - diferencias: `[{"key": "name", "problem": "falta", "expected": "estudio"}, {"key": "area", "problem": "sobra", "got": "Estudio"}]`

## 12. Artefactos

| Archivo | Contenido |
|---|---|
| `predictions.jsonl` | una línea por ejemplo: esperado, generado, parseado, acierto y latencia |
| `failures.jsonl` | solo los fallos, con el detalle de argumentos |
| `summary.json` | métricas agregadas para reutilizar en la tesis |
| `meta.json` | versiones, hardware y hash del dataset |
| `report.md` | este reporte |

## 13. Limitaciones

- Una sola ejecución greedy: no mide varianza entre muestras ni calibración de probabilidades.
- Se evalúa un único adaptador (el indicado arriba), sin comparar checkpoints intermedios.
- El acierto exige coincidencia exacta (normalizada) de argumentos: una llamada con un argumento distinto cuenta como fallo, aunque el resto sea correcto.
