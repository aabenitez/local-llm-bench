# Ideas para más adelante

Funciones y gráficos que el proyecto tuvo en su primera versión y que se quitaron para enfocarlo en
`tools/measure.py` y la página. Quedan acá como referencia de qué miden otros benchmarks y qué se
podría sumar después.

## De dónde salen

La primera versión del repo (todavía con el nombre `llm-bench-3090`) tenía un "benchmark completo" que no
usaba `llama-bench`, sino que medía a través del servidor:

1. levantaba `llama-server` con cada modelo y medía cuánto tardaba en quedar listo;
2. le hacía pedidos con [**llama-benchy**](https://github.com/eugr/llama-benchy), una herramienta que mide
   cualquier servidor compatible con la API de OpenAI al estilo de `llama-bench`
   (presentada en el post de r/LocalLLaMA
   [*How to easily benchmark your models with…*](https://www.reddit.com/r/LocalLLaMA/comments/1qp8sov/how_to_easily_benchmark_your_models_with/));
3. mientras tanto muestreaba las GPUs con `nvidia-smi` (VRAM, uso, consumo y temperatura);
4. al final, `generar_graficos.py` armaba 14 gráficos, dos CSV y un informe HTML.

Los scripts siguen en el historial de git. Para verlos o recuperarlos:

| Archivo | Qué hacía | Ver la última versión |
|---|---|---|
| `bench_windows.ps1` / `.bat` | Benchmark completo en Windows | [bench_windows.ps1](https://github.com/aabenitez/local-llm-bench/blob/105208b/bench_windows.ps1) |
| `bench_linux.sh` | Benchmark completo en Linux | [bench_linux.sh](https://github.com/aabenitez/local-llm-bench/blob/105208b/bench_linux.sh) |
| `generar_graficos.py` | Gráficos, CSV e informe HTML | [generar_graficos.py](https://github.com/aabenitez/local-llm-bench/blob/105208b/generar_graficos.py) |

```bash
git show 105208b:generar_graficos.py > generar_graficos.py   # recupera un archivo en la carpeta actual
```

## Funciones a explorar

Lo que `llama-bench` (y por lo tanto `measure.py`) no mide hoy:

| Función | Qué mide y para qué sirve | Cómo se medía | Idea para sumarla a `measure.py` |
|---|---|---|---|
| **Tiempo hasta el primer token (TTFT)** | Cuánto tarda en empezar a responder. Es lo que más se siente en un chat con mucho contexto o con documentos largos. | llama-benchy contra `llama-server` | Levantar `llama-server`, mandar un pedido con streaming y medir el tiempo hasta el primer fragmento. Se puede estimar como `pp / velocidad de lectura`, pero medido incluye la cola y la plantilla del chat. |
| **Varios usuarios a la vez (concurrencia)** | Tokens/s totales con 1, 2, 4… pedidos simultáneos. Sirve para un servidor compartido (familia, oficina, agentes en paralelo). | `--concurrencia "1 2 4"` de llama-benchy, con `llama-server --parallel N` | Mismo esquema que TTFT, lanzando N pedidos en paralelo con hilos. `llama-batched-bench` de llama.cpp también da una aproximación sin servidor. |
| **VRAM máxima usada** | Si el modelo entra con margen o está al límite (como Nemotron Lightning en la 3090, con 24.223 de 24.576 MiB). | `nvidia-smi --query-gpu=memory.used` cada 1 s, menos lo que ya estaba ocupado | **Hecho con NVIDIA**: `measure.py` muestrea con `nvidia-smi` (campo `vram_gib`). Falta AMD: `rocm-smi`/`amd-smi`, o `/sys/class/drm/*/device/mem_info_vram_used` en Linux. En Mac no aplica (memoria unificada). |
| **Consumo, temperatura y eficiencia** | Vatios promedio de la GPU, temperatura máxima y **tokens por julio** (tokens/s ÷ vatios). Compara equipos por costo de energía y no solo por velocidad. | `power.draw` y `temperature.gpu` de `nvidia-smi` | **Hecho con NVIDIA**: el mismo muestreo, separado por fase de `llama-bench` (`pp_power_w`, `tg_power_w`, `temp_max_c`). Falta AMD (`rocm-smi --showpower`) y Mac (`powermetrics`, necesita sudo). |
| **Tiempo de carga** | Cuánto tarda el modelo en quedar listo. Depende del disco (NVMe Gen 4 vs Gen 5) y de la RAM. | Tiempo hasta que `llama-server` responde en `/health` | Medir con un reloj el arranque de `llama-server` hasta que `/health` responde, o el tiempo total de una corrida corta de `llama-bench`. Separar siempre la primera descarga. |
| **Varios tamaños de prompt** | La velocidad de lectura cambia con el tamaño del prompt (512 vs 2048 tokens). | `--pp "512 2048"` | `llama-bench -p 512,2048` ya lo admite; habría que decidir si la página lo muestra, porque rompe la comparación con los datos actuales (todos con `-p 512`). |
| **Prompts de longitud exacta** | llama-benchy usa el tokenizer original del modelo para armar prompts de exactamente N tokens a través del servidor. | Columna `tokenizer_hf` de `models.txt` | Solo hace falta si se mide a través del servidor; `llama-bench` ya genera prompts exactos. Por eso la columna sigue en `models.txt`, aunque hoy no se usa. |
| **Exportar a CSV y Excel** | Datos consolidados en `resumen.csv` y en `resumen_excel.csv` (con `;` y coma decimal, para Excel en español). | `generar_graficos.py` | Un `--csv` en `build_index.py` que exporte `data/index.json`. |
| **Informe HTML autocontenido** | Un solo archivo con tablas y todos los gráficos, para mandar por mail o adjuntar. | `generar_graficos.py` | La página ya cumple ese rol; se podría sumar un botón "Descargar como imagen o PDF". |

## Catálogo de gráficos

Los 14 gráficos que generaba `generar_graficos.py`, con matplotlib. Es un buen resumen de lo que suelen mostrar
los benchmarks de LLM locales. La columna "Hoy" dice si la página ya tiene algo equivalente con los datos actuales.

| # | Gráfico | Qué muestra | Datos que necesita | Hoy |
|---|---|---|---|---|
| 01 | Velocidad de generación | Barras horizontales: tokens/s al escribir, sin contexto, 1 usuario, con desvío estándar. Una barra por equipo y modelo. | tg | Sí: tabla "Resumen por modelo" |
| 02 | Velocidad de lectura del prompt | Lo mismo para la lectura del prompt (prefill). | pp | Sí: tabla |
| 03 | Generación con contexto largo | Las barras de 01 con el contexto máximo medido (ej. 16k). Simula una conversación larga. | tg a 16k | Sí: tabla y gráfico de líneas |
| 04 | Mapa de calor de generación | Filas = modelos, columnas = contexto acumulado; el color es la velocidad. Uno por equipo. | tg por contexto | Parcial: gráfico de líneas |
| 05 | Mapa de calor de TTFT | Igual, con el tiempo hasta el primer token (colores invertidos: menos es mejor). | TTFT | No (falta TTFT) |
| 06 | Degradación por contexto | Paneles por modelo: % de la velocidad sin contexto que conserva al llenarse (100 % = no se frena). | tg por contexto | Parcial: columna "Caída tg 0→16k" |
| 07 | VRAM utilizada | Barras con líneas de referencia en 24 GB y 48 GB. Muestra qué modelos entran y con cuánto margen. | VRAM máxima | Sí: tabla "Memoria y consumo", en amarillo o rojo cerca del límite |
| 08 | Eficiencia energética | Tokens por julio = tokens/s ÷ vatios promedio de la GPU. | consumo | Sí: columna "Tokens por julio" |
| 09 | Tiempo de carga | Segundos hasta que el servidor queda listo (menos es mejor). | tiempo de carga | No |
| 10 | VRAM vs. velocidad | Dispersión: eje X = VRAM, eje Y = tokens/s. Arriba a la izquierda = rápido y liviano. Líneas en 24 y 48 GB. | VRAM y tg | Sí: gráfico "VRAM frente a velocidad", con la VRAM del equipo marcada |
| 11 | Concurrencia | Paneles por modelo: tokens/s totales según usuarios simultáneos (1, 2, 4…). | concurrencia | No |
| 12 | Comparativa de generación | Diferencia porcentual de cada equipo o modo de GPU frente a una base. Barras a la derecha = más rápido. | tg de varios equipos | Sí: tabla "Comparación entre equipos" (en veces, ×) |
| 13 | Comparativa de lectura | Lo mismo con la lectura del prompt. | pp de varios equipos | Sí: tabla de comparación |
| 14 | Efecto de NVLink | Mismo equipo y modo de GPU, con NVLink frente a sin NVLink, modo por modo. "1 GPU" funciona como control (debería dar ~0 %). | corridas con y sin NVLink | Parcial: los modos aparecen como equipos aparte |

Detalles de diseño que valía la pena conservar:
- **Paleta apta para daltonismo**, con un color fijo por equipo en todos los gráficos.
- **Formato numérico en español** (1.234,5) y un CSV aparte para Excel en español.
- **Desvío estándar visible** en las barras, para no sobreinterpretar diferencias chicas.
- **Líneas de referencia** en los límites de VRAM (24 y 48 GB), que hacen evidente qué entra y qué no.

## Orden sugerido si se retoma

1. ~~**VRAM máxima y consumo** durante `measure.py`~~: hecho para NVIDIA (`vram_gib`, `pp_power_w`, `tg_power_w`,
   `temp_max_c`, opcionales en `data/schema.json`). Falta `quick_bench.ps1` y AMD.
2. ~~**Gráficos 07, 08 y 10 en la página**~~: hecho en la tarjeta "Memoria y consumo".
3. **TTFT y concurrencia** con un modo `--servidor` en `measure.py` que levante `llama-server`. Son números de
   otra naturaleza, así que conviene guardarlos aparte y no mezclarlos con los de `llama-bench`.
