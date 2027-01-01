# Local LLM Bench: velocidad de LLMs locales en cualquier PC

[English](README.md) | **Español**

Kit para medir la velocidad real de modelos de lenguaje que corren en tu propia PC con **llama.cpp**.
Guarda los resultados en un formato abierto, un archivo por equipo, y genera **gráficos analíticos y comparativos**.
Empezó con una o dos **NVIDIA RTX 3090 (24 GB)**, con o sin **NVLink**, procesadores **AMD Ryzen X3D**
y una mini PC HP con la iGPU **Radeon 780M**; el objetivo es comparar muchas configuraciones de hardware y sistemas operativos.

> **Autoría:** proyecto realizado por **Alcides A. Benitez** junto con **Claude Pro (Opus 5.5, esfuerzo medio)** de Anthropic.
> **Fecha:** 23 de octubre de 2026.
>
> Los comandos, los parámetros, la API de la central y los mensajes de los scripts están en inglés. La guía detallada está en [GUIDE.es.md](GUIDE.es.md) (y [en inglés](GUIDE.md)).

---

## Cómo se ve

La página de resultados está en [localllmbench.io](https://localllmbench.io) y en [GitHub Pages](https://aabenitez.github.io/local-llm-bench/).

![Página de resultados: hardware del equipo elegido y comparación entre dos equipos, en tokens por segundo](docs/img/overview-es.png)

![Gráficos de la velocidad de generación y de lectura del prompt a medida que crece el contexto, una línea por modelo](docs/img/charts-es.png)

| ¿Qué modelo me conviene? | Calidad de las respuestas | Panel de control (corre en tu PC) |
|---|---|---|
| <a href="docs/img/guide-es.png"><img src="docs/img/guide-es.png" alt="¿Qué modelo me conviene?" width="250"></a> | <a href="docs/img/quality-es.png"><img src="docs/img/quality-es.png" alt="Calidad de las respuestas" width="250"></a> | <a href="docs/img/panel-es.png"><img src="docs/img/panel-es.png" alt="Panel de control (corre en tu PC)" width="250"></a> |

**Para sumar tu PC** en Windows alcanza con un archivo: [LocalLLMBench.bat](https://localllmbench.io/download/LocalLLMBench.bat). Los pasos,
también para Linux y macOS, están en [localllmbench.io/#join](https://localllmbench.io/#join).

Hacé clic en una imagen para agrandarla. Capturas del 31 de diciembre de 2026, con mediciones reales; el sitio puede tener otras más nuevas.

## Objetivo

Responder con datos medidos, no con estimaciones, preguntas como:

- ¿Qué modelos entran en 24 GB (o 48 GB) de VRAM y a qué velocidad responden?
- ¿Cuánto se frena cada modelo cuando la conversación acumula contexto (4K, 16K tokens)?
- ¿Conviene más un modelo grande cuantizado o uno chico con más precisión?
- ¿Cuánto influye la CPU (7800X3D frente a 9950X3D) y la RAM DDR5 en los modelos que no entran del todo en la GPU?
- ¿Cuánto se gana con una segunda RTX 3090? ¿Y cuánto aporta el puente **NVLink**?

## Base del proyecto

- Las mediciones usan `llama-bench` de [**llama.cpp**](https://github.com/ggml-org/llama.cpp), que descarga los modelos GGUF directamente de Hugging Face.
- La primera versión también medía a través de `llama-server` con [**llama-benchy**](https://github.com/eugr/llama-benchy)
  (tiempo hasta el primer token, concurrencia, consumo). Esas funciones y sus gráficos quedan como ideas en [docs/ideas.md](docs/ideas.md).
- La configuración de varias GPUs (`-sm layer`, `-sm tensor`, `GGML_CUDA_P2P`) sigue la
  [guía oficial de multi-GPU de llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md).

## Continuación de la HP 805 G9

Este repo también continúa las pruebas de
[llm-local-hp-805-g9](https://github.com/aabenitez/llm-local-hp-805-g9), que se hicieron en una HP Elite SFF 805 G9
con la iGPU Radeon 780M. Se trajo lo siguiente:

- **Los mismos modelos**, con los mismos repos y cuantizaciones: están al final de `models.txt`.
- **Las mediciones de la HP**, ahora en `data/machines/HP-805G9-780M.json`.
- **La misma medición**: `tools/measure.py` repite en cada equipo el comando exacto que se usó en la HP
  (`llama-bench -fa on -p 512 -n 128 -d 0,4096,16384`) y guarda los resultados en el mismo formato.
  Así los números de las dos máquinas se pueden comparar.
- **`index.html`**, la página de gráficos de la HP, ahora con un selector de equipo, una tabla comparativa y un selector de idioma.
  Sirve para GitHub Pages.
- **`server/`**, el servidor diario en modo router (`models.ini` + `run.bat`), adaptado a CUDA y a 24 GB de VRAM.

## Compatibilidad

| Componente | Soportado |
|---|---|
| **Sistema operativo** | Windows, Linux y macOS (`measure.py`) |
| **GPU** | Cualquiera que soporte llama.cpp (CUDA, ROCm, Vulkan, Metal, SYCL) o solo CPU. 1 o 2 GPUs; con NVIDIA, con o sin NVLink. |
| **CPU** | Cualquiera. Probado en AMD Ryzen 7 7800X3D y Ryzen 7 8700G. |
| **RAM** | Los modelos que necesitan más RAM que la del equipo se saltan automáticamente. |
| **Requisitos de software** | llama.cpp (`llama-bench`, y `llama-server` para el servidor diario) y Python 3.8+ |

## Contenido

| Archivo | Descripción |
|---|---|
| `models.txt` | Lista editable de modelos, contexto, RAM mínima y flags por modelo |
| `tools/measure.py` | **Medición rápida multiplataforma** (Windows, Linux, macOS; CUDA, ROCm, Vulkan, Metal, SYCL o solo CPU) con `llama-bench`, comparable entre todos los equipos |
| `data/machines/<equipo>.json` | Un archivo por equipo: su ficha (hardware, comando usado, notas) y todas sus mediciones |
| `data/schema.json` | Formato de los datos (JSON Schema), con versión |
| `data/index.json` | Todos los equipos en un solo archivo, el que lee la página. Se genera solo: no editarlo a mano |
| `data/translations.json` | Traducción de las notas y chips de las fichas al inglés, portugués, alemán, francés, hindi y chino (la página tiene selector de idioma) |
| `tools/build_index.py` | Valida `data/machines/` y arma `data/index.json` (GitHub también lo corre en cada push y pull request) |
| `tools/panel.py` / `panel.bat` | **Panel de control en el navegador**: elegir los modelos (con sugerencias según tu hardware), lanzar la medición y seguirla en vivo |
| `LocalLLMBench.bat` / `tools/start.py` | **Un solo archivo para Windows**: consigue Python portátil si falta, este kit y el llama.cpp justo para la PC (con SHA256 comprobado), y abre el panel |
| `tools/runlock.py` | Una sola medición a la vez: el candado que comparten `measure.py` y el panel |
| `tools/gguf_meta.py` | Lee del archivo GGUF el contexto con el que se entrenó un modelo (para `--suite long`) |
| `tools/machine_uid.py` | El id aleatorio de esta PC (`~/.local-llm-bench/machine_id`), que distingue equipos con el mismo hardware |
| `tools/publish.py` | Publica una medición en el servidor público de resultados, después de mostrar qué se envía y preguntar |
| `tools/moe_tune.py` | Busca el mejor `--n-cpu-moe` de los modelos MoE híbridos en cada equipo (`measure.py --tune-moe`) |
| `tools/checks.py` | Controles del equipo antes de medir: velocidad de la RAM (EXPO/XMP), plan de energía, CPU ocupada, otros programas de LLM, temperatura de la GPU, VRAM en uso, límite de potencia y enlace PCIe (NVIDIA; en Linux también AMD con `amdgpu`: temperatura, memoria en uso y uso de la GPU) |
| `tools/hw_detail.py` | Más datos de hardware para la ficha (núcleos, caché L3, tipo de RAM, límite de potencia de la GPU, enlace PCIe, bus de memoria). `--update` los agrega a un equipo ya medido |
| `tools/quality.py` | Calidad de las respuestas por modelo y cuantización (HellaSwag, Winogrande, MMLU, ARC, perplejidad) con `llama-perplexity`, guardada en `data/quality.json` |
| `tools/mmlu_pro.py` | MMLU-Pro con respuestas escritas a través de `llama-server`: opcional y muy larga (horas por modelo; la completa, días) |
| `tools/hub.py` | Central de resultados en tu red: una PC sirve la página y recibe los resultados de las demás, sin git |
| `tools/machine_from_issue.py` | Convierte un issue "Agregar mi equipo" en el archivo del equipo y un pull request (lo usa una GitHub Action) |
| `tools/test_*.py` | Pruebas de las herramientas, con salidas de ejemplo de cada backend (GitHub las corre en Linux y Windows) |
| `CONTRIBUTING.md` | Cómo compartir resultados y contribuir |
| `THIRD_PARTY_NOTICES.md` | Licencia de los logos de los fabricantes de modelos y aviso de marcas |
| `LICENSE` / `LICENSE-DATA` | Licencias: MIT para el código, CC BY 4.0 para los datos |
| `index.html` | Página con tablas y gráficos de `data/` (GitHub Pages) |
| `server/` | Servidor diario con todos los modelos y selector en el chat (`models.ini`, `run.bat`, `download-models.bat` y sus versiones `.sh`) |
| `GUIDE.es.md` / `GUIDE.md` | Guía detallada (español / inglés): instalación, uso, opciones y NVLink |
| `docs/ideas.md` | Funciones y gráficos para explorar más adelante (tiempo hasta el primer token, concurrencia, VRAM, consumo…) |

## Uso

Todos los comandos se corren desde la carpeta del repo. Las herramientas solo necesitan **Python 3.8+** (sin paquetes
extra) y **llama.cpp** con `llama-bench` en el `PATH` (o su ruta con `--bench`).

### 1. Medir tu equipo: `tools/measure.py`

Funciona en Windows, Linux y macOS, con cualquier backend de llama.cpp (CUDA, ROCm, Vulkan, Metal, SYCL) o solo CPU.

```bash
python tools/measure.py --list                            # GPUs detectadas, id del equipo y modelos; no mide
python tools/measure.py                                   # los 11 modelos de la HP en la primera GPU
python tools/measure.py --only gpt-oss-20b,lfm2.5-8b-q4   # solo esos modelos (nombres de models.txt)
python tools/measure.py --all                             # toda la lista de models.txt
python tools/measure.py --device Vulkan1                  # otra GPU (los nombres salen en --list)
python tools/measure.py --device none                     # solo CPU
python tools/measure.py --modes "1gpu 2gpu-layer"         # con 2 GPUs
```

La primera vez, cada modelo se descarga de Hugging Face. Los resultados se guardan en `data/machines/<equipo>.json`
y `data/index.json` se regenera solo.

| Opción | Por defecto | Qué hace |
|---|---|---|
| `--list` | | Muestra GPUs, id del equipo y modelos, y sale sin medir |
| `--only a,b` | los modelos de la HP | Mide solo esos modelos (primera columna de `models.txt`) |
| `--all` | | Mide todos los modelos de `models.txt` |
| `--device X` | primera GPU | GPU del modo `1gpu`, por ejemplo `CUDA0`, `Vulkan1`, `MTL0`, o `none` para solo CPU |
| `--modes "..."` | según las GPUs | `1gpu`, `2gpu-layer`, `2gpu-tensor`, `2gpu-row` (los de 2 GPUs necesitan 2 GPUs del mismo backend) |
| `--machine ID` | `CPU-RAM-GPU` | Id del equipo, por ejemplo `7800X3D-32GB-RTX3090` (también es el nombre del archivo) |
| `--nvlink auto\|yes\|no` | `auto` | Fuerza el estado de NVLink si la detección falla (NVIDIA, 2 GPUs) |
| `--no-p2p` | | No activa `GGML_CUDA_P2P=1` en los modos de 2 GPUs |
| `--no-telemetry` | | No muestrea VRAM máxima, consumo y temperatura: con `nvidia-smi` (NVIDIA) o, en Linux, con los sensores del driver `amdgpu` en sysfs (AMD, incluidas iGPUs como la Radeon 780M, con Vulkan o ROCm) |
| `--no-live` | | No muestra la línea de estado en vivo (tiempo, temperatura, potencia, uso de la GPU en AMD, VRAM y fase, cada un segundo). Usa las muestras de la telemetría; en las pruebas su efecto quedó dentro del ruido entre corridas |
| `--tune-moe` | | En los modelos MoE híbridos (`--n-cpu-moe` en `models.txt`), primero busca el `--n-cpu-moe` más bajo que entra en la VRAM de este equipo, con pruebas cortas al contexto más largo, y mide con ese. Con `--suite long`, un valor por contexto |
| `--light` | | Perfil liviano, para equipos sin placa de video: Qwen2.5-1.5B (1 GB) y, con 16 GB de RAM o más, LFM2.5-8B (4,8 GB), si no se piden otros con `--only`, y sin el contexto de 16k |
| `--wait` | | Si hay otra medición corriendo (consola o panel), espera a que termine. Sin esto, se detiene con un mensaje que dice cuál está corriendo |
| `--events` | | También imprime líneas de progreso para otros programas (`@@{json}`): lo que lee `tools/panel.py` |
| `--no-checks` | | No hace los controles del equipo antes de medir (`tools/checks.py`: velocidad de la RAM, plan de energía, CPU ocupada, otros programas de LLM, temperatura de la GPU, VRAM en uso, límite de potencia, enlace PCIe). Solo avisan, y quedan en `checks.json` en la carpeta de la corrida |
| `--strict` | | Se detiene si un control antes de medir da una advertencia |
| `--suite bench\|server\|all\|long\|kv\|spec` | `bench` | `server` mide a través de `llama-server`: tiempo de carga, tiempo hasta el primer token (512, 4k y 16k tokens) y 1, 2, 4 y 8 usuarios a la vez. `all` corre las dos. `long` mide con 32k, 64k y 128k de contexto, hasta el contexto con el que se entrenó cada modelo, con caché KV q8_0 donde la f16 no entra. `kv` mide cada modelo con la caché KV en f16, q8_0 y q4_0, con contexto vacío y con 32k. `spec` mide la decodificación especulativa con `llama-server`: sin ella, con n-gramas y con un modelo borrador chico |
| `--mmlu-pro [sample\|full]` | no | Después de medir la velocidad, también prueba las respuestas con MMLU-Pro (sección 8). Es exhaustiva: `sample` hace 500 preguntas (de una a tres horas por modelo en una RTX 3090), `full` las 12.032 (de uno a tres días por modelo). Si se corta, sigue donde quedó |
| `--server RUTA` | junto a `llama-bench` | Ruta de `llama-server` (también `LLAMA_SERVER`) |
| `--no-save` | | Mide sin tocar `data/` |
| `--upload URL` | | Al terminar, manda los resultados a una central local (sección 3) |
| `--token T` | | Token de la central; hace falta con `--upload` si la central corre con `--lan` |
| `--results-server URL` | `LLM_BENCH_SERVER` | Servidor público de resultados (sección 10; por defecto https://localllmbench.io, `off` lo apaga). Al terminar una medición guardada muestra qué se enviaría y pregunta si publicarla (`[y/N]`, no por defecto) |
| `--publish` / `--no-publish` | | Publica en `--results-server` sin preguntar / no pregunta nunca |
| `--bench RUTA` | se busca solo | Ruta a `llama-bench` (también `LLAMA_BENCH` o `LLAMA_DIR`) |
| `--models ARCHIVO` | `models.txt` | Otra lista de modelos |
| `--data CARPETA` | `data/` | Otra carpeta de datos |
| `--fa`, `--depth`, `--pp`, `--tg`, `--reps` | `on`, `0,4096,16384`, `512`, `128`, `3` sin contexto y `1` con 4k y 16k (`--suite long`: `1`; `kv`: `3`) | Parámetros de la medición. **Conviene no cambiarlos**, así los resultados se pueden comparar |

### 2. Ver la página de resultados

`index.html` lee `data/index.json`, así que hay que abrirla desde un servidor web (con doble clic, el navegador lo bloquea):

```bash
python -m http.server 8000        # y abrir http://localhost:8000
```

La versión publicada está en <https://aabenitez.github.io/local-llm-bench/> y se actualiza sola después de cada merge.

### 3. Juntar resultados de varias PCs: `tools/hub.py`

Una PC hace de **central**: sirve la página y recibe los resultados de las demás PCs de la red local.

```bash
python tools/hub.py serve                 # solo esta PC: http://127.0.0.1:8000
python tools/hub.py serve --lan           # toda la red local: muestra su dirección y un token
```

En las otras PCs:

```bash
python tools/measure.py --upload http://192.168.0.14:8000 --token <token>                         # mide y sube
python tools/hub.py upload data/machines/<equipo>.json --to http://192.168.0.14:8000 --token <token>   # sube un archivo ya medido
```

| Opción de `serve` | Por defecto | Qué hace |
|---|---|---|
| `--lan` | apagado | Escucha en la red local y exige un token para subir (lo genera si no se pasa) |
| `--token T` | | Elige el token en lugar de generarlo |
| `--port N` | `8000` | Puerto |
| `--data CARPETA` | `data/` | Dónde guarda los resultados, con el mismo formato del repo |

La central valida cada envío contra el esquema, suma solo las mediciones nuevas y no expone otros archivos del repo.
API: `GET /api/status`, `GET /api/machines`, `POST /api/machines` (cuerpo: el archivo de un equipo; encabezado `X-Token`).
Está pensada para una red de confianza, no para internet. En Windows, permití Python en **redes privadas** cuando lo pregunte.

### 4. Validar los datos: `tools/build_index.py`

```bash
python tools/build_index.py            # valida data/machines/ y regenera data/index.json
python tools/build_index.py --check    # solo comprueba (lo que corre GitHub en cada push y pull request)
python tools/build_index.py --format   # además reescribe cada archivo de equipo con el formato canónico
python tools/build_index.py --migrate  # convierte los archivos de equipo del formato v1 al v2
```

Hay que correrlo después de editar a mano un archivo de equipo. Con el paquete `jsonschema` instalado valida contra
`data/schema.json` completo; sin él, hace las comprobaciones básicas.

El formato de los datos va por la versión 2, con claves en inglés (`schema_version`, `machine`, `measurements`, `name`,
`notes`…). La versión 1 tenía la misma estructura con claves en español (`version_esquema`, `equipo`, `mediciones`,
`nombre`, `notas`…). Los archivos v1 se siguen aceptando: `measure.py`, la central y el formulario de
GitHub los convierten solos, y `--migrate` convierte los que estén en `data/machines/`.

### 5. Servidor para el uso diario: `server/`

`llama-server` en modo router, con todos los modelos de `server/models.ini` en un selector dentro del chat:

```bat
server\download-models.bat      :: opcional: descarga los modelos por adelantado
server\run.bat                  :: chat en http://127.0.0.1:8080
```

En Linux o macOS: `server/download-models.sh` y `server/run.sh`.

### 6. Dos GPUs y NVLink

Con dos GPUs del mismo backend, `measure.py` mide cada modelo en los modos `1gpu`, `2gpu-layer`
y (solo CUDA) `2gpu-tensor`, y cada modo se guarda como un equipo aparte terminado en `-NVLink` o `-PCIe`.
Para comparar con y sin NVLink hay que correr dos veces: con el puente y sin él. El paso a paso está en la sección 3 de
[GUIDE.es.md](GUIDE.es.md).

### 7. Pruebas

```bash
python -m unittest discover -s tools -v
```

Usan salidas de ejemplo de cada backend, así que corren sin GPU. GitHub las corre en Linux y Windows.

### 8. Calidad de las respuestas: `tools/quality.py`

La velocidad depende del equipo; la calidad de las respuestas depende solo del modelo y su cuantización.
`tools/quality.py` la mide una vez por cuantización con `llama-perplexity` de llama.cpp y la guarda en `data/quality.json`:

```bash
python tools/quality.py --list                     # modelos descargados y qué ya está medido
python tools/quality.py --only qwen2.5-coder-7b-q4 # un modelo
python tools/quality.py                            # todos los descargados que falten
python tools/quality.py --tests mmlu,arc --force   # medir de nuevo
```

| Prueba | Qué mide | Tamaño |
|---|---|---|
| HellaSwag | Sentido común: cómo sigue una situación | 400 tareas fijas |
| Winogrande | A qué se refiere un pronombre ambiguo | 1267 tareas |
| MMLU | Conocimiento general en 57 materias (conjunto de validación) | 1548 preguntas |
| ARC-Challenge | Preguntas de ciencia difíciles | 299 preguntas |
| Perplejidad | wikitext-2, menos es mejor; solo se compara entre cuantizaciones del mismo modelo | 144 fragmentos de 512 tokens |

Los archivos de prueba (unos 13,5 MB) se descargan la primera vez en `results/datasets/` y se verifican con SHA256.
Son pruebas de opción múltiple que se califican con las probabilidades del modelo, pensadas para modelos base: en modelos
instruct o de razonamiento sirven como indicador general y, sobre todo, para comparar cuantizaciones del mismo modelo.
Si llama.cpp todavía no puede correr una prueba con la arquitectura de un modelo (pasa con Qwen4-35B-A3B), queda anotado sin puntaje
y la página dice por qué; con una versión más nueva de llama.cpp, `--force` la vuelve a intentar.
La página las muestra en **Calidad de las respuestas**, con un gráfico de **velocidad frente a calidad** del equipo elegido
que marca la frontera: los modelos a los que ningún otro supera en las dos cosas a la vez. Un modelo de 7B tarda unos 2 minutos en una RTX 3090.

**MMLU-Pro (opcional, muy larga): `tools/mmlu_pro.py`.** Las pruebas de arriba no dejan razonar al modelo. Esta sí: el
modelo recibe cada pregunta en su formato de chat a través de `llama-server`, razona (hasta 4096 tokens) y escribe su
respuesta; después se controla la letra elegida. Las preguntas, de 14 materias, tienen hasta diez opciones. **Es una
prueba exhaustiva**: en una RTX 3090, la muestra de 500 preguntas tarda de una a tres horas por modelo, y la completa (12.032) de uno a
tres días por modelo, así que con varios modelos puede durar días o semanas. Tarda más si el modelo no entra en la VRAM.

```bash
python tools/measure.py --only sage-a1.5-iq4 --mmlu-pro        # después de medir la velocidad: 500 preguntas
python tools/measure.py --only sage-a1.5-iq4 --mmlu-pro full   # todas: puede durar días
python tools/mmlu_pro.py --only sage-a1.5-iq4                  # solo MMLU-Pro
python tools/mmlu_pro.py --compare                             # qué está medido, y modelo contra modelo
```

También es una opción del panel. Si se corta, al correrla de nuevo sigue donde quedó (las respuestas quedan en
`results/mmlu_pro/`). Las preguntas (9 MB, [licencia MIT](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)) se bajan una
sola vez. La muestra es siempre la misma, así los modelos se pueden comparar; su margen es de unos ±4 puntos. El puntaje se guarda en
`data/quality.json` cuando el modelo termina, y la página lo muestra en su propia sección y en una columna al lado de MMLU, que
aparecen solo cuando hay algo medido. No es el puntaje que publica el fabricante, ni se compara con él.

**Puntajes publicados.** `data/published.json` guarda lo que cada fabricante informa para su propio modelo a precisión
completa (MMLU-Pro, GPQA, LiveCodeBench, AIME, IFEval, SWE-bench Verified), con el nombre de la prueba tal como lo
publica, el modo (con o sin razonamiento) y el enlace a la fuente. No se miden acá: la página los muestra en su propia
tabla, **Puntajes publicados por los fabricantes**, como contexto. Para sumar uno, copiá una fila, cargá solo números
que el fabricante publica para ese mismo modelo (no para su modelo base) y corré `python tools/build_index.py`, que lo valida.

### 9. Panel de control en el navegador: `tools/panel.py`

Una página web local para medir sin la consola: muestra el equipo y los controles antes de medir, lista los modelos de
`models.txt` con su tamaño, dónde corren (todo en la VRAM, VRAM + RAM o no entran), si ya están descargados y el último
resultado en este equipo, y sugiere cuáles medir.

```bash
python tools/panel.py              # abre http://127.0.0.1:8770 (en Windows también: panel.bat)
```

- **Modelos sugeridos**: los de referencia (los que se midieron en la HP y en todos los equipos, así se pueden comparar)
  que entran enteros en la VRAM de la GPU con lugar para 16k de contexto, y que la RAM y la cantidad de GPUs permiten.
  Sin GPU, los chicos. Los botones eligen los sugeridos, los descargados o todos los que entran; se puede sumar o sacar
  cualquiera.
- Antes de arrancar muestra el tiempo estimado y, si algún modelo no está descargado, pide confirmación con la lista y
  lo que hay que bajar.
- Mientras mide: modelo y fase, tiempo, temperatura, potencia y VRAM cada un segundo, y los resultados a medida que
  salen, comparados con la medición anterior del mismo modelo. **Detener** corta la medición (y llama-bench/llama-server).
- Corre `tools/measure.py --events` con los modelos elegidos, así que guarda los mismos archivos y de la misma forma.
- Puede ajustar `--n-cpu-moe` a este equipo antes de medir los modelos MoE híbridos (`--tune-moe`).
- **Agregar MMLU-Pro**: suma la prueba exhaustiva de calidad (sección 8) al final de la medición. Avisa que puede durar días, muestra el
  tiempo estimado y pide confirmación; se puede detener y seguir otro día.
- **Prueba rápida**: hasta 3 modelos chicos ya descargados, solo llama-bench y sin guardar. Un par de
  minutos para comparar drivers o versiones de llama.cpp con la columna «vs. anterior».
- **Compartir en GitHub**: al terminar una medición guardada, abre el formulario [Agregar mi equipo](https://github.com/aabenitez/local-llm-bench/issues/new?template=new-machine.yml)
  con `<equipo>.share.json` ya cargado (o lo copia al portapapeles si es muy largo para la dirección).
- **Publicar en el servidor** (https://localllmbench.io por defecto, ver la sección 10): después de una medición guardada muestra qué se
  enviaría y la publica solo si confirmás; después enlaza la corrida y el historial de la PC.
- Si hay otra medición corriendo (desde la consola), dice cuál y ofrece **esperar** a que termine (arranca sola) o **detenerla**.
- Solo escucha en 127.0.0.1 y no acepta pedidos de otras páginas.

### 10. Servidor público de resultados (en desarrollo)

Un servidor de resultados, que corre aparte en un VPS, donde cada subida es una **corrida** con un id corto que asigna
el servidor (`/r/a7Kx92Qe`), cada PC tiene su historial (`/m/<uid>`) y cada placa de video o procesador tiene una página con todo lo
medido con esa pieza (`/gpu/nvidia-geforce-rtx-3090`, `/cpu/<nombre>`); esta misma página muestra todo eso.
Publicar es siempre **opcional**: no se manda nada si no lo elegís.

```bash
python tools/measure.py                     # al final: muestra qué se envía y pregunta [y/N]
python tools/publish.py results/quick/<corrida>/<equipo>.share.json   # una medición vieja
python tools/panel.py                       # botón "Publicar en el servidor" tras una medición guardada (con confirmación)
python tools/measure.py --results-server https://bench.example.org    # otro servidor
```

**¿Qué modelo me conviene?** ([`/?pick`](https://localllmbench.io/?pick), también en [GitHub Pages](https://aabenitez.github.io/local-llm-bench/?pick)):
elegís tu placa o su VRAM y muestra qué modelos entran con 16k de contexto, con su velocidad y calidad medidas. Un modelo entra si la
VRAM que usó deja 1 GiB libre, o si ya se midió en esa placa. La calidad es el promedio de HellaSwag, Winogrande, MMLU y ARC-C; los
empates dentro del margen de error los gana el más rápido. Para el mejor equilibrio, duplicar la velocidad vale 5 puntos de calidad.
Para una placa sin mediciones se muestran las velocidades de la más medida como referencia, y así lo dice.

**Comparar lado a lado** ([`/?vs=`](https://localllmbench.io/?vs=), también en [GitHub Pages](https://aabenitez.github.io/local-llm-bench/?vs=)):
elegís dos placas o dos equipos y muestra cuántas veces más rápido es uno que el otro, con el detalle por modelo de generación, lectura del
prompt, eficiencia, consumo y VRAM. Solo cuentan los modelos medidos en los dos con la misma cuantización; el resumen es la media
geométrica, y una diferencia menor al 3 % se toma como empate. La dirección guarda la comparación, así que se puede compartir.

**Portada.** Muestra al entrar la PC con más modelos medidos (si empatan, la más antigua), así que una subida nueva no la cambia. Los
botones eligen entre esa y las últimas 5 PCs distintas, con un enlace para ver todas. **Últimas corridas** (solo en el servidor) lista las
10 más nuevas, aunque sean de la misma PC. **Comparación entre placas** tiene una columna por placa, con la
mediana de las PCs que la tienen, y no una por PC. Si dos PCs tienen el mismo nombre, se distinguen por los 4 primeros caracteres de su
uid.

**Estadística por placa** (solo en el servidor): la página de cada placa muestra cómo se reparten todas las corridas subidas, y la de cada
corrida o PC, dónde queda la tuya («rinde el 97 % de una RTX 3090 típica»). Cada velocidad se divide por la mediana de esa placa con el
mismo modelo, así que se comparan corridas con modelos distintos. Cuentan todas las subidas, también varias de la misma PC; los valores
bajo, típico y alto (percentiles 5, 50 y 95) aparecen a partir de 5 corridas. El [ranking](https://localllmbench.io/machines) muestra
primero la mediana de cada placa.

**CSV.** Cada tabla de la página tiene un enlace **Descargar CSV**, listo para Excel: los números van sin unidades ni separador de miles, y
con el separador decimal del idioma elegido.

El servidor por defecto es **https://localllmbench.io** (ver el [ranking de PCs](https://localllmbench.io/machines)); otra
dirección va en `--results-server` / `--server` o en la variable `LLM_BENCH_SERVER`, y `LLM_BENCH_SERVER=off` apaga la
oferta. Sin una
consola interactiva (scripts, el panel) `measure.py` no pregunta ni publica: muestra el comando de `publish.py`.
`--publish` publica sin preguntar y `--no-publish` no pregunta nunca.

- **Sin cuentas:** la primera subida de una PC (su `uid` aleatorio, ver `tools/machine_uid.py`) recibe un token
  secreto, que se guarda en `~/.local-llm-bench/tokens.json` (uno por servidor; respaldalo junto con `machine_id`);
  las siguientes de ese uid tienen que traerlo, así nadie más
  puede subir a nombre de esa PC.
- **Qué se guarda:** la ficha del equipo (hardware, sistema, versión de llama.cpp), el uid aleatorio de la PC, las
  mediciones y la fecha de subida. Del token, solo su hash.
- **Qué no se guarda:** direcciones IP, nombres de usuario, números de serie ni registros de acceso.
- **API** (las subidas usan el mismo formato y la misma validación que el formulario de issues, `data/schema.json`):
  `POST /api/runs` (un documento de equipo con `machine.uid`; `Authorization: Bearer <token>` desde la segunda subida;
  responde el id de la corrida y su dirección), `GET /api/runs/<id>`, `GET /api/machines/<uid>`, `GET /api/runs?limit=N`
  y `GET /data/index.json` (todas las corridas visibles, en el formato de `data/index.json`).

## Agregar un equipo

1. Correr `python tools/measure.py` en tu PC. Crea o actualiza `data/machines/<equipo>.json` y regenera `data/index.json`.
   El id del equipo (por ejemplo `7800X3D-32GB-RTX3090`) describe el hardware, así que dos PCs pueden compartirlo. La primera corrida
   crea un **uid** aleatorio para la PC en `~/.local-llm-bench/machine_id` (no dice nada del hardware ni de vos) y lo guarda en la
   ficha. Si `data/machines/<equipo>.json` ya es de otro uid, tus resultados van a `<equipo>-<6 caracteres de tu uid>`; el bot de
   issues y la central hacen lo mismo. Si reinstalás, respaldá ese archivo para que las corridas nuevas sigan sumando al mismo equipo.
2. Revisar la página localmente (ver [Uso, sección 2](#2-ver-la-página-de-resultados)).
3. Compartirlo:
   - **Sin git:** pegar `<equipo>.share.json` en el formulario [Agregar mi equipo](https://github.com/aabenitez/local-llm-bench/issues/new?template=new-machine.yml).
     `measure.py` y el panel (botón **Compartir en GitHub**) lo escriben en cada corrida en `results/quick/<fecha>_<equipo>/` y muestran dónde está: tiene
     solo las mediciones de esa corrida, así que entra en un issue (GitHub admite 65.536 caracteres). Un bot lo valida y abre el pull request.
   - **Con git:** abrir un pull request con esos dos archivos. GitHub valida los datos contra `data/schema.json`.
   - **Solo en tu red:** subirlo a una central local con `--upload` (ver [Uso, sección 3](#3-juntar-resultados-de-varias-pcs-toolshubpy)).

Detalles en [CONTRIBUTING.md](CONTRIBUTING.md#español).

`measure.py` detecta las GPUs con `llama-bench --list-devices`, así que no depende de herramientas del fabricante.
En Linux, la velocidad de la RAM necesita `dmidecode` con permisos de root; sin eso queda en blanco, y se puede agregar a mano
en `hardware.ram_mts` del archivo del equipo (se conserva en las corridas siguientes).

La ficha también guarda núcleos, hilos y caché L3 del procesador, tipo y cantidad de módulos de RAM, y de cada placa NVIDIA
su límite de potencia, enlace PCIe y ancho del bus de memoria (AMD en Linux: solo el límite de potencia). Lo que el sistema no
informa se omite, y no se leen números de serie. Para agregarlos a una PC ya medida, sin volver a medir:

```
python tools/hw_detail.py --update data/machines/<equipo>.json
python tools/build_index.py
```

## Qué mide y qué genera

Cada modelo se mide con `llama-bench` y los mismos parámetros en todos los equipos
(`-fa on -p 512 -n 128 -d 0,4096,16384`), así los números se pueden comparar:

- **Generación (tg, tokens/s):** la velocidad a la que el modelo escribe.
- **Lectura del prompt (pp, tokens/s):** la velocidad de procesamiento de la entrada.
- Las dos con **0, 4K y 16K tokens de contexto previo**, para ver cuánto se frena cada modelo en conversaciones largas.
- Media de las repeticiones: 3 con contexto vacío y 1 con 4k y 16k (hasta diciembre de 2026, 5 en todos). Con contexto, la primera ya
  queda a menos de un 4 % del promedio de 5 en 9 de cada 10 casos, y cada una vuelve a llenarlo; sin contexto, la lectura del prompt dura
  una fracción de segundo y varía mucho más. `--reps N` usa las mismas en todos, y cada fila guarda las suyas en `reps`.
- La ficha del equipo: CPU, GPUs, RAM y su velocidad, sistema operativo, backend, driver y versión de llama.cpp.

Los resultados quedan en `data/machines/<equipo>.json` y la página ([`index.html`](index.html)) los muestra en tablas,
gráficos y una comparación entre equipos. La salida cruda de llama-bench y los logs quedan en `results/quick/<fecha>_<equipo>/`.

El tiempo hasta el primer token, la concurrencia, la VRAM, el consumo y otros gráficos que usan otros benchmarks
están en [docs/ideas.md](docs/ideas.md) como funciones a explorar.

## Modelos soportados (lista por defecto)

Todos son GGUF que llama.cpp descarga de Hugging Face. Podés agregar, quitar o cambiar la cuantización en `models.txt`.

| Modelo | Cuantización | VRAM aprox. | Requisito |
|---|---|---|---|
| Qwen3 8B | Q4_K_M y Q8_0 | 6–10 GB | 1 GPU |
| Llama 3.1 8B Instruct | Q4_K_M | ~6 GB | 1 GPU |
| Qwen3 14B | Q4_K_M | ~10 GB | 1 GPU |
| gpt-oss-20b | MXFP4 (nativa) | ~13 GB | 1 GPU |
| Mistral Small 3.2 24B Instruct | Q4_K_M | ~16 GB | 1 GPU |
| Gemma 3 27B IT | Q4_K_M | ~20 GB | 1 GPU (caché KV q8_0) |
| Qwen3 32B | Q4_K_M | ~23 GB | 1 GPU (caché KV q8_0) |
| Qwen3 30B-A3B Instruct 2507 (MoE) | Q4_K_M | ~20 GB | 1 GPU |
| Qwen3-Coder 30B-A3B Instruct (MoE) | Q4_K_M | ~20 GB | 1 GPU |
| Qwen3 30B-A3B Instruct 2507 (MoE) | Q8_0 | ~33 GB | Híbrido GPU+CPU con 1 GPU; completo en 2 GPUs |
| gpt-oss-120b (MoE) | MXFP4 (nativa) | ~65 GB | Híbrido GPU+CPU, 64 GB de RAM |
| Llama 3.3 70B Instruct | IQ4_XS | ~38 GB | 2 GPUs |
| Qwen3 32B | Q8_0 | ~35 GB | 2 GPUs |
| Gemma 3 27B IT | Q8_0 | ~29 GB | 2 GPUs |
| GLM-4.5-Air (MoE) | Q4_K_M | ~73 GB | 2 GPUs + CPU, 64 GB de RAM |

Modelos que vienen de la HP 805 G9 (tamaño del archivo medido en la HP):

| Modelo | Cuantización | Archivo | Requisito |
|---|---|---|---|
| LFM2.5-8B-A1B (MoE) | Q4_K_M | 4,8 GiB | 1 GPU |
| Qwen2.5-Coder 7B Instruct | Q4_K_M | 4,4 GiB | 1 GPU |
| Nemotron Nano 9B v2 | Q4_K_M | 6,1 GiB | 1 GPU |
| Nemotron-9B-OpenCode | Q4_K_M | ~5,7 GB | 1 GPU |
| Gemma 4 E4B IT | Q4_K_M | 4,62 GiB | 1 GPU |
| Gemma 4 26B A4B IT (MoE) | UD-Q4_K_M | 15,8 GiB | 1 GPU |
| GLM-4.7-Flash (MoE) | UD-Q4_K_XL | 16,3 GiB | 1 GPU |
| Qwen3.6-35B-A3B (MoE) | IQ4_XS | 17,6 GiB | 1 GPU |
| Nemotron 3.5 Lightning 30B A3B (MoE) | UD-Q4_K_M | 23,5 GiB | 1 GPU, muy justo (pico 24.223 de 24.576 MiB con 32k); `--n-cpu-moe 2` si falta memoria |

gpt-oss-20b y Qwen3-Coder 30B-A3B también se usaron en la HP; están en la tabla de arriba.

Modelos recomendados (diciembre 2026), elegidos por su puntaje en el Artificial Analysis Intelligence Index.
Los tres son de razonamiento, de repos oficiales:

| Modelo | Cuantización | Archivo | Requisito |
|---|---|---|---|
| Apriel 1.6 15B Thinker (ServiceNow) | Q4_K_M | 8,2 GiB | 1 GPU |
| Nemotron 3 Nano 30B A3B (NVIDIA, MoE) | Q4_K_M | 20,9 GiB | 1 GPU |
| Qwen3-VL 32B Thinking (Alibaba) | Q4_K_M | 18,4 GiB | 1 GPU, justo con 16k de contexto |

Los modelos "híbridos" (`--n-cpu-moe`) dejan parte de los expertos MoE en la CPU y la RAM.
Son los que muestran diferencias entre procesadores y entre configuraciones de memoria.

## Notas

- La primera corrida descarga los modelos: unos 250 GB con la lista completa. El tiempo de carga de esa corrida incluye la descarga.
- El modo `2gpu-tensor` de llama.cpp es experimental: no admite muchos MoE ni caché KV cuantizada.
- Los valores de `--n-cpu-moe` son estimados para una GPU de 24 GB. `measure.py --tune-moe` busca el mejor para cada equipo.

## Licencia

- **Código** (scripts, herramientas, página): [MIT](LICENSE).
- **Datos** (`data/`): [CC BY 4.0](LICENSE-DATA). Se pueden reutilizar para cualquier fin, incluso comercial,
  citando *Local LLM Bench (https://github.com/aabenitez/local-llm-bench), de Alcides A. Benitez y colaboradores*.
- Las contribuciones se aceptan con las mismas reglas: código bajo MIT, mediciones bajo CC BY 4.0.
- llama.cpp y cada modelo mantienen sus propias licencias.
