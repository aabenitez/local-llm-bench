# Local LLM Bench: guía detallada

[English](GUIDE.md) | **Español**

Benchmark de LLMs locales con llama.cpp, empezado en una HP 805 G9 y en 1 o 2x RTX 3090 + Ryzen X3D.

Este kit mide la velocidad real de varios modelos en tu PC con `llama-bench` de **llama.cpp**, siempre con el mismo
comando, y muestra los resultados de todos los equipos en una página con tablas y gráficos.

| Archivo | Para qué sirve |
|---|---|
| `models.txt` | Lista de modelos a probar (editable). |
| `tools/measure.py` | Medición en cualquier sistema (sección 4). |
| `tools/panel.py` / `panel.bat` | Panel de control en el navegador: elegir los modelos (con sugerencias según el hardware) y seguir la medición en vivo (sección 4). |
| `measure.ps1` / `measure.bat` | La misma medición, versión original para Windows + NVIDIA (sección 4). |
| `index.html` + `data/` | Página y datos de todos los equipos (sección 4). |
| `tools/build_index.py` | Valida los datos y arma `data/index.json`, que es lo que lee la página. |
| `tools/quality.py` | Calidad de las respuestas por modelo y cuantización (HellaSwag, Winogrande, MMLU, ARC, perplejidad); ver el README, sección 8. |
| `tools/hub.py` | Central de resultados en tu red: junta las mediciones de varias PCs sin usar git (sección 4). |
| `server/` | Servidor para el uso diario con todos los modelos (sección 5). |
| `docs/ideas.md` | Funciones y gráficos para explorar más adelante (TTFT, concurrencia, VRAM, consumo). |

## 1. Requisitos

1. **llama.cpp** con el backend de tu GPU. Tiene que incluir `llama-bench` (y `llama-server` para el servidor diario).
   - Windows con NVIDIA: bajá `llama-*-bin-win-cuda-*.zip` (y el zip `cudart`) desde
     [releases](https://github.com/ggml-org/llama.cpp/releases), descomprimí ambos en la misma carpeta y agregala al PATH.
     Con AMD o Intel en Windows sirve el zip `vulkan`.
   - Linux: bajá el release para tu GPU o compilá, por ejemplo con `cmake -B build -DGGML_CUDA=ON && cmake --build build -j`
     (`-DGGML_VULKAN=ON` o `-DGGML_HIP=ON` para AMD). Después agregá `build/bin` al PATH.
   - macOS: `brew install llama.cpp` (usa Metal).
   - Si no está en el PATH, `measure.py` acepta `--bench <ruta>` o las variables `LLAMA_BENCH` y `LLAMA_DIR`.
2. **Python 3.8 o más nuevo**, sin paquetes extra.
3. **Driver de la GPU** actualizado. Con NVIDIA, `nvidia-smi` se usa (si está) para el driver y NVLink.
4. Opcional: **uv** para servir la página localmente (sección 4); también anda `python -m http.server`.

## 2. Sobre los modelos y el hardware

- **Con el modelo entero en la VRAM**, la CPU y la RAM casi no influyen. Un 7800X3D y un 9950X3D van a dar casi lo mismo,
  y la velocidad de la RAM tampoco cambia nada (se comprobó en la 3090 midiendo a 4800 y a 6000 MT/s).
- **Los modelos híbridos** (`qwen3-30b-a3b-q8`, `gpt-oss-120b`, `glm-4.5-air-q4`) usan `--n-cpu-moe` y dejan parte de los expertos MoE en la CPU y la RAM DDR5.
  Ahí se ven las diferencias de CPU, de cantidad de núcleos y de ancho de banda de RAM.
  El valor de `--n-cpu-moe` en `models.txt` es estimado. `python tools/measure.py --only qwen3-30b-a3b-q8 --tune-moe`
  primero busca el valor más bajo que entra en tu VRAM: corre pruebas cortas de llama-bench al contexto más largo
  (16k), mira el pico de VRAM con nvidia-smi (dejando 512 MiB libres) y después mide con el valor encontrado.
  Cuanto más bajo, más parte del modelo corre en la GPU y más rápido va. Tarda unos minutos por modelo; las
  pruebas quedan en `results/quick/<fecha>_<equipo>/moe_tuning.json`. Si el valor cambia, podés actualizarlo en `models.txt`.
- `gpt-oss-120b` y `glm-4.5-air-q4` necesitan **64 GB de RAM**. Con 32 GB se saltan automáticamente.
- Si un modelo falla por falta de memoria (`out of memory` en el log de `results/quick/<fecha>_<equipo>/<modelo>.log`),
  probá alguna de estas opciones en `models.txt`:
  - agregar `-ctk q8_0 -ctv q8_0`;
  - subir `--n-cpu-moe`.
- Para comparar justo, cerrá juegos, navegadores con video y otras apps que usen la GPU.

## 3. Dos GPUs, con y sin NVLink

Con 2 GPUs del mismo backend, `measure.py` y `measure.ps1` prueban cada modelo en varios **modos de GPU**:

| Modo | Flags de llama-bench | Qué mide |
|---|---|---|
| `1gpu` | `-dev CUDA0` | Referencia. |
| `2gpu-layer` | `-dev CUDA0/CUDA1 -sm layer -ts 1/1` | Reparto por capas: las GPUs trabajan por turnos. Pasa poco tráfico entre ellas, así que NVLink casi no influye. Sirve para que entren modelos de hasta ~45 GB. |
| `2gpu-tensor` | `-dev CUDA0/CUDA1 -sm tensor -ts 1/1` | Paralelismo de tensores (**experimental** en llama.cpp, solo CUDA): ambas GPUs calculan cada capa a la vez. Pasa mucho tráfico entre ellas: **aquí se nota NVLink**. |
| `2gpu-row` | `-dev CUDA0/CUDA1 -sm row -ts 1/1` | Obsoleto, opcional (`--modes "... 2gpu-row"`). |

Puntos importantes:
- En los modos de 2 GPUs con NVIDIA se exporta `GGML_CUDA_P2P=1`, que permite copias directas entre GPUs.
  Si ves cuelgues o resultados raros, usá `--no-p2p` (en `measure.ps1`: `-NoP2P`).
- El modo tensor no admite caché KV cuantizada (se quitan `-ctk`/`-ctv` automáticamente) ni muchos modelos MoE.
  Esos casos quedan registrados como error y la medición sigue con el resto.
- En `models.txt` hay modelos que **solo** entran en 48 GB (`gpus_min = 2`): Llama 3.3 70B, Qwen3 32B Q8, Gemma 3 27B Q8 y GLM-4.5-Air.
  La columna `args_2gpu` deja usar otros flags en 2 GPUs, por ejemplo menos `--n-cpu-moe`.
- Para que llama.cpp aproveche NVLink en Linux conviene compilarlo con NCCL:
  `cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_NCCL=ON`.

Cada modo queda como un equipo aparte en `data/machines/` (por ejemplo `9950X3D-96GB-RTX3090-2gpu-layer-NVLink`),
así la página los muestra en el selector y la tabla comparativa los pone lado a lado.

### Medir con y sin NVLink

El estado de NVLink se detecta solo con `nvidia-smi topo -m` y queda al final del id del equipo (`-NVLink` o `-PCIe`).
No se puede apagar desde el script, así que hay que hacer **dos corridas**:

1. **Con NVLink** (puente puesto):
   ```bash
   python tools/measure.py --modes "1gpu 2gpu-layer 2gpu-tensor"
   ```
2. **Sin NVLink**, desactivándolo de alguna de estas formas y volviendo a correr el mismo comando:
   - **Quitar el puente NVLink** con la PC apagada. Es lo más seguro y funciona en Linux y Windows.
   - **Linux sin tocar el hardware:** crear `/etc/modprobe.d/nvlink-off.conf` con `options nvidia NVreg_NvLinkDisable=1`, regenerar el initramfs (`sudo update-initramfs -u` en Ubuntu/Debian) y reiniciar.
     Para volver a activarlo, borrá ese archivo, regenerá el initramfs y reiniciá.
   - **Windows:** en muchas GeForce el NVLink solo funciona con SLI activado en *Panel de control de NVIDIA → Configurar SLI*. Desactivar SLI suele equivaler a "sin NVLink".
     Confirmalo con `nvidia-smi nvlink -s`.
3. Verificá que el encabezado muestre `NVLink=no`. Si la detección falla, forzalo con `--nvlink no` (en `measure.ps1`: `-NvLink no`).
4. Como los ids terminan distinto (`-NVLink` y `-PCIe`), las dos corridas no se pisan y la página las compara.
   El modo `1gpu` funciona como control: debería dar casi lo mismo en las dos.

## 4. Medición, comparable entre equipos

### En cualquier sistema: `tools/measure.py`

`measure.py` hace la misma medición que `measure.ps1` (abajo) en Windows, Linux o macOS, con cualquier backend de
llama.cpp: CUDA, ROCm, Vulkan, Metal, SYCL o solo CPU. Necesita Python 3.8 o más nuevo (sin paquetes extra) y `llama-bench`.

```bash
python tools/measure.py --list                            # GPUs detectadas, id del equipo y modelos; no mide
python tools/measure.py                                   # los 11 modelos de la HP en la primera GPU
python tools/measure.py --only gpt-oss-20b,lfm2.5-8b-q4
python tools/measure.py --all                             # toda la lista de models.txt
python tools/measure.py --device Vulkan1                  # otra GPU (los nombres salen en --list)
python tools/measure.py --device none                     # solo CPU
python tools/measure.py --modes "1gpu 2gpu-layer"         # con 2 GPUs
```

Las opciones son las mismas que las de `measure.ps1`, en minúscula y con guiones (`--fa`, `--reps`, `--depth`,
`--machine`, `--bench`, `--no-save`, `--no-p2p`, `--nvlink`); la tabla completa está en el [README](README.es.md#uso). Detecta las GPUs con `llama-bench --list-devices`;
`nvidia-smi` solo se usa, si está, para el driver, NVLink y la telemetría de la GPU: con NVIDIA la muestrea unas 10 veces
por segundo mientras corre `llama-bench` y guarda, en cada fila, la VRAM máxima (`vram_gib`), la potencia media al leer
y al generar (`pp_power_w`, `tg_power_w`) y la temperatura máxima (`temp_max_c`). También lee por qué la GPU baja la
frecuencia (`clocks_throttle_reasons`) y guarda qué parte del tiempo medido lo hizo por calor o por el hardware
(`thermal_throttle_pct`) y por llegar a su límite de potencia (`power_cap_pct`, normal a plena carga). Desde el 5 % por
calor avisa que el resultado puede salir bajo, y la página marca el modelo. La página las muestra en
**Memoria y consumo**. `--no-telemetry` la desactiva. En Linux la misma telemetría funciona con GPUs **AMD** (Vulkan o
ROCm) sin programas extra: lee los sensores del driver `amdgpu` en `/sys/class/drm/cardN/device` (temperatura, potencia,
uso de la GPU, VRAM + GTT). En una iGPU como la Radeon 780M, la "VRAM" es la VRAM reservada más la memoria compartida (GTT),
y la potencia es la de todo el chip (CPU incluida). La línea `Sensors:` del inicio muestra qué tarjeta se asoció a cada
dispositivo de llama.cpp. En Linux, la velocidad de la RAM sale de `dmidecode`, que
necesita root: si no, queda en blanco y se puede agregar a mano en `hardware.ram_mts` del archivo del equipo (se conserva).

Corre una sola medición a la vez: `measure.py`, `measure.ps1` y el panel de control toman el mismo candado (`tools/runlock.py`, un archivo bloqueado por el sistema en la carpeta temporal, que se libera solo si el proceso termina). Dos a la vez compartirían la GPU y las dos darían menos. La segunda se detiene y dice cuál está corriendo (desde dónde, desde qué hora, qué modelos); con `--wait` / `-Wait` espera a que termine. `python tools/runlock.py` muestra quién está midiendo.

Antes de medir, `tools/checks.py` busca lo que hace que una corrida dé menos de lo que el equipo puede, y avisa:
RAM más lenta que en los resultados guardados del equipo (EXPO/XMP apagado, por ejemplo después de actualizar la BIOS), notebook con batería o plan de ahorro de energía, CPU ocupada o poca RAM libre, otros programas de LLM abiertos (`llama-server`, Ollama, LM Studio…) y, con NVIDIA, una GPU todavía caliente, VRAM ya ocupada, GPU en uso, límite de potencia por debajo del de fábrica o enlace PCIe más angosto que la ranura.
Los resultados quedan en `checks.json` dentro de la carpeta de la corrida (`results/quick/…`). La medición sigue igual; `--strict` la detiene y `--no-checks` los saltea. `python tools/checks.py` hace solo los controles.

Con `--suite server` (o `--suite all`) también mide a través de `llama-server`, como lo usaría un chat
(`tools/server_bench.py`). Para cada modelo levanta `llama-server` con los mismos flags, `-np 8` y caché KV unificada,
y mide:
- **tiempo de carga**: segundos hasta que `/health` responde (el archivo del modelo suele estar ya en la caché del sistema);
- **tiempo hasta el primer token**: un prompt nuevo de exactamente 512, 4096 y 16384 tokens, sin caché de prompt, 3 veces cada uno;
- **concurrencia**: 1, 2, 4 y 8 pedidos a la vez (512 tokens de entrada y 128 de salida cada uno), dos veces cada uno:
  tokens/s en total, tokens/s por usuario y tiempo medio hasta el primer token.

Estos números incluyen el servidor HTTP y el reparto entre slots, así que se guardan aparte, en
`server_measurements` del archivo del equipo, y la página los muestra en su propia tarjeta.

Con `--suite long` mide **contextos largos**: una corrida de llama-bench por profundidad, con 32k, 64k y 128k tokens
ya en el contexto (`-fa on -p 512 -n 128`, 3 repeticiones por defecto). Lee del archivo GGUF el contexto con el que
se entrenó el modelo (`tools/gguf_meta.py`) y saltea las profundidades que lo pasan. Si una profundidad no entra en
la VRAM con la caché KV del modelo (f16), prueba de nuevo con `-ctk q8_0 -ctv q8_0`; si tampoco entra, corta ahí,
porque las mayores necesitan todavía más. "No entra" incluye también las corridas que terminan bien pero cuyo pico
de VRAM dejó menos de 512 MiB libres: en Windows el driver pasa a la memoria compartida en vez de fallar, y esas
corridas son mucho más lentas, así que no se guardan. Cada repetición vuelve a llenar el contexto: en la 3090,
gpt-oss-20b (entero en la GPU) tardó menos de 2 minutos las tres profundidades; los híbridos tardan bastante más. Las filas son mediciones normales con
un `depth` mayor (y `-ctk q8_0` en `args` cuando hizo falta); la página las muestra en **Contextos largos**.
En los híbridos, el `--n-cpu-moe` de `models.txt` está ajustado para 16k: con más contexto la caché KV le quita VRAM a
los expertos y puede no entrar. Con `--suite long --tune-moe` busca el `--n-cpu-moe` más bajo que entra en cada
contexto antes de medirlo (las mismas pruebas cortas de `--tune-moe`, partiendo del valor encontrado para el contexto
anterior, porque uno mayor nunca necesita menos), y mantiene la caché KV f16 del modelo. Cada fila guarda en `args`
el valor que usó, y la página lo muestra en la columna `--n-cpu-moe`.

Con `--suite spec` mide la **decodificación especulativa** con `llama-server`, con pedidos de chat reales a temperatura
0 (256 tokens, 2 repeticiones): escribir código nuevo, devolver un archivo dado con cambios y texto común. Cada variante
arranca su propio servidor: sin especulación (la referencia), **n-gramas** (`--spec-type ngram-simple`, búsquedas de
4 tokens que proponen hasta 16; copia fragmentos que ya están en la conversación, así que ayuda sobre todo al editar)
y, si el modelo tiene uno en `BORRADORES` (`tools/measure.py`), un **modelo borrador** de la misma familia (`-hfd`,
hasta 8 tokens por paso), que `llama-server` descarga la primera vez (unos 0,6 GB). Las filas van a
`server_measurements` con `"test": "speculative"`, el método (`spec`), el tipo de pedido (`prompt_kind`), la velocidad
(`tg_tps`) y la parte de los tokens propuestos que se aceptó (`accept_pct`); la página las muestra en **Decodificación
especulativa**, con cuántas veces más rápido va cada método.

Con `--suite kv` compara los tipos de **caché KV**: el mismo modelo con `-ctk`/`-ctv` en f16, q8_0 y q4_0, con contexto
vacío y con 32k (`-fa on`, 3 repeticiones por defecto). La caché que el modelo tenga en `models.txt` se reemplaza en
cada corrida, y los híbridos mantienen su `--n-cpu-moe`. Si un tipo no entra con 32k (misma regla: 512 MiB libres), de
ese tipo queda solo el contexto vacío. Las filas llevan `"test": "kv"` para que las demás tablas no las mezclen; la
página las muestra en **Caché KV**, con la diferencia contra f16 y un contexto máximo estimado: cuánto crece la VRAM por
token entre 0 y 32k, hasta llenar la GPU, y como mucho el contexto con el que se entrenó el modelo (`ctx_train`, leído del GGUF).

En la PC con 7800X3D + RTX 3090 genera el mismo equipo (`7800X3D-32GB-RTX3090`) y la misma ficha que `measure.ps1`, así que
se pueden usar indistintamente. Las pruebas están en `tools/test_*.py` (`python -m unittest discover -s tools`).

### En el navegador: el panel de control

`python tools/panel.py` (o `panel.bat` en Windows) abre una página para elegir los modelos, ver cuáles entran en el
equipo y cuáles se sugieren, y lanzar y seguir la medición en vivo. Por debajo corre `measure.py`; ver el README,
sección 9.

### En Windows con NVIDIA: `measure.ps1`

`measure.ps1` repite en esta PC la medición que se hizo en la HP Elite SFF 805 G9
(repo [llm-local-hp-805-g9](https://github.com/aabenitez/llm-local-hp-805-g9)):

```
llama-bench -hf <repo:cuant> -dev CUDA0 -ngl 99 -fa on -p 512 -n 128 -d 0,4096,16384 -r 5
```

La única diferencia con la HP es el dispositivo: allá era `-dev Vulkan1` (la Radeon 780M).

```bat
measure.bat                                       :: los 11 modelos de la HP
measure.bat -Only "gpt-oss-20b,lfm2.5-8b-q4"      :: solo esos
measure.bat -Only all                             :: toda la lista de models.txt
measure.bat -FlashAttn "on,off"                   :: también sin flash attention
measure.bat -GpuModes "2gpu-layer 2gpu-tensor"    :: con 2 GPUs, solo esos modos
```

| Opción | Defecto | Qué hace |
|---|---|---|
| `-Machine` | se arma solo, ej. `7800X3D-32GB-RTX3090` | Nombre del equipo en los resultados. Usá uno distinto por PC o configuración (por ejemplo, antes y después de activar EXPO). |
| `-Only` | los modelos de la HP | Lista de nombres de `models.txt` separados por coma, o `all`. |
| `-Gpus` | las 2 primeras | Índices de GPU de `nvidia-smi`, por ejemplo `"0,1"`. |
| `-GpuModes` | `1gpu` (con 2 GPUs: `"1gpu 2gpu-layer 2gpu-tensor"`) | Modos de GPU a probar (sección 3). |
| `-NvLink` | `auto` | Forzar `yes` o `no` si la detección de NVLink falla. |
| `-NoP2P` | no | No activar `GGML_CUDA_P2P=1` en los modos de 2 GPUs (si ves cuelgues o resultados raros). |
| `-Device` | `CUDA` + primera GPU | Dispositivo del modo `1gpu`. Ver nombres con `llama-bench --list-devices`. |
| `-Depth` / `-PP` / `-TG` / `-Reps` | `0,4096,16384` / `512` / `128` / `5` | Conviene no cambiarlos: así los resultados se comparan con los de la HP. |
| `-Bench` | se busca solo | Ruta a `llama-bench.exe`. También se busca en `LLAMA_DIR`, en el PATH y junto a `llama-server.exe`. |
| `-NoSave` | no | Mide sin tocar `data/`. |
| `-NoTelemetry` | no | No muestrea VRAM máxima, consumo y temperatura con `nvidia-smi`. |
| `-NoLive` | no | No muestra la línea de estado en vivo (temperatura, potencia, VRAM y fase, cada un segundo). |
| `-NoChecks` | no | No hace los controles del equipo antes de medir (`tools/checks.py`, necesita Python; ver `measure.py` arriba). |
| `-Strict` | no | Se detiene si un control antes de medir da una advertencia. |
| `-Wait` | no | Si hay otra medición corriendo (consola, panel u otro `measure.ps1`), espera a que termine en vez de detenerse. |
| `-Suite` | `bench` | `server` o `all`: también tiempo de carga, primer token y concurrencia con `llama-server` (corre `tools/measure.py --suite server`, necesita Python). |

Qué hace con cada modelo:

1. Si no está en la caché de Hugging Face, lo descarga primero mostrando la barra de progreso.
2. Toma de `models.txt` la RAM mínima y los flags del modelo. `--n-cpu-moe`, `-ctk` y `-ctv` se pasan a
   llama-bench; `--no-mmproj` se ignora porque llama-bench no carga el proyector de imágenes.
   En los modos de 2 GPUs usa la columna `args_2gpu` cuando existe (`-` = sin flags), y en `2gpu-tensor`
   quita `-ctk`/`-ctv` porque ese modo no admite caché KV cuantizada.
   Los modelos con `gpus_min = 2` solo se miden en los modos de 2 GPUs.
3. Mide una vez por cada modo de GPU y guarda los resultados en `data/machines/<equipo>.json`: un archivo por equipo,
   con su ficha y una fila por profundidad de contexto (mismo formato que las de la HP más `gpu_mode` y `nvlink`).
   Si se mide dos veces, la segunda queda como `run` 2 y la página muestra el promedio. Si cambiaron los flags de
   `args` (por ejemplo otro `--n-cpu-moe`), la página muestra solo las corridas con los flags más recientes.
4. La ficha del archivo tiene la CPU, la GPU, el driver, la RAM y su velocidad, el sistema y la versión de llama.cpp
   (como texto en `chips` y estructurada en `hardware`), y en 2 GPUs el modo y el enlace.
   Si editás a mano `name`, `short_name`, `notes` o algún dato de `hardware` que el script no detecta (por ejemplo `ram_channels`), se conservan.
5. Al final corre `tools/build_index.py`, que valida todos los equipos y arma `data/index.json`.
   Si cambiás un archivo de `data/machines/` a mano, corré `python tools/build_index.py` antes de commitear;
   GitHub lo comprueba en cada push y en cada pull request (formato en `data/schema.json`).

La página tiene selector de idioma (español, inglés, portugués, alemán, francés, hindi y chino). Si escribís una nota nueva,
agregá su traducción en `data/translations.json` (la clave es el texto exacto en español); si no, se muestra en español.

Los JSON crudos de llama-bench y los logs quedan en `results/quick/<fecha>_<equipo>/`.

### Con dos GPUs

Con 2 GPUs, `measure.ps1` mide cada modelo en los modos de la sección 3:

| Modo | Flags de llama-bench | Equipo en los resultados |
|---|---|---|
| `1gpu` | `-dev CUDA0` | `9950X3D-96GB-RTX3090` |
| `2gpu-layer` | `-dev CUDA0/CUDA1 -sm layer -ts 1/1` | `9950X3D-96GB-RTX3090-2gpu-layer-NVLink` |
| `2gpu-tensor` | `-dev CUDA0/CUDA1 -sm tensor -ts 1/1` | `9950X3D-96GB-RTX3090-2gpu-tensor-NVLink` |
| `2gpu-row` (opcional) | `-dev CUDA0/CUDA1 -sm row -ts 1/1` | `...-2gpu-row-NVLink` |

Cada modo queda como un equipo aparte, así la página los muestra en el selector y la tabla comparativa los pone
lado a lado con la HP y con la 3090 sola. El final del nombre dice `-NVLink` o `-PCIe` según lo que se detecte,
así que para comparar con y sin NVLink alcanza con correr dos veces (con el puente y sin él, como explica la
sección 3) y los resultados no se pisan.

Los índices `CUDA0`/`CUDA1` coinciden con los de `nvidia-smi`: el script fija `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
En los modos de 2 GPUs exporta `GGML_CUDA_P2P=1`, salvo con `-NoP2P`.

### Ver la página

`index.html` lee `data/index.json` y `data/translations.json`, así que hay que abrirla desde un servidor web
(abriéndola con doble clic, el navegador bloquea la lectura). Por ejemplo, con uv:

```bat
uv run python -m http.server 8000
```

y abrir `http://localhost:8000`. Con más de un equipo aparece un selector y la tabla **Comparación entre equipos**,
que dice cuántas veces más rápido es cada equipo frente al primero (la HP).

Para publicarla, activar GitHub Pages en el repo (rama `main`, carpeta raíz). Se actualiza sola con cada push de `data/`.

### Juntar resultados de varias PCs: la central

Si tenés varias PCs en tu casa, oficina o laboratorio, una puede hacer de **central**: sirve la página con todos
los equipos y recibe los resultados de las demás por la red local. No hace falta git ni GitHub.

En la PC central:

```bash
python tools/hub.py serve --lan
```

Muestra la dirección (por ejemplo `http://192.168.0.14:8000`) y un **token** para subir datos. En las otras PCs:

```bash
python tools/measure.py --upload http://192.168.0.14:8000 --token <token>        # mide y sube
python tools/hub.py upload data/machines/<equipo>.json --to http://192.168.0.14:8000 --token <token>   # sube un archivo ya medido
```

La página queda en esa misma dirección, para verla desde cualquier dispositivo de la red, incluido el celular.

Cómo funciona:
- Guarda todo en `data/` (o en otra carpeta con `--data`), con el mismo formato del repo. Después se puede commitear,
  o mandar cada archivo con el formulario de issue.
- Valida cada envío contra el esquema. Si el equipo ya existe, suma solo las mediciones nuevas, igual que el formulario de GitHub.
- Sin `--lan` solo responde en esta PC (`http://127.0.0.1:8000`). Con `--lan` escucha en la red local y exige el token
  para subir (lo genera solo, o se elige con `--token`). Leer la página no pide token.
- Otras opciones: `--port 8080`; `measure.py --no-save --upload ...` sube sin escribir en la carpeta local.
- Windows pregunta la primera vez si Python puede usar la red: hay que permitirlo para **redes privadas**.
- Está pensada para una red de confianza, no para exponerse a internet.

## 5. Servidor para el uso diario

`server/` tiene el mismo servidor de la HP: `llama-server` en **modo router**, que deja todos los modelos
en un selector del chat y los carga de a uno.

```bat
server\download-models.bat    :: baja los modelos de la lista (una sola vez)
server\run.bat                :: levanta el servidor
```

Después abrir `http://127.0.0.1:8080` y elegir el modelo junto al cuadro de texto. Otros programas
(Continue, AnythingLLM, Aider, Open WebUI) se conectan a `http://127.0.0.1:8080/v1`.

Cambios de `server/models.ini` frente al de la HP:

| Ajuste | HP (Radeon 780M) | Esta PC (RTX 3090) |
|---|---|---|
| `device` | `Vulkan1` | `CUDA0` |
| Contexto por defecto | 16k | 32k |
| gpt-oss-20b y Nemotron Nano 9B v2 | 32k | 64k: casi no gastan memoria por contexto |
| Qwen3-Coder, GLM-4.7-Flash, Qwen2.5-Coder, OpenCode | 16k | 32k |
| Nemotron 3.5 Lightning | no estaba (no entraba) | agregado, entero en la GPU (muy justo; `n-cpu-moe = 2` si falta memoria) |

Los contextos son estimados. Si un modelo da `out of memory` al cargarlo, bajar su `ctx-size`.
Lo que se pasa por línea de comandos pisa a `models.ini`, así que el contexto y el dispositivo se cambian solo ahí.
La explicación completa de cada clave está en el README del repo de la HP.

`run.bat` y `download-models.bat` buscan llama.cpp en la variable `LLAMA_DIR`, en una carpeta `llama.cpp`
dentro de `server\` y en el PATH.

## 6. Preparar la PC con 7800X3D + RTX 3090 (Windows 11)

1. **Activar EXPO en el BIOS.** La RAM es un kit DDR5-6000 C36; si Windows informa 4800 MT/s, el perfil EXPO está apagado
   (un reseteo del BIOS, por ejemplo al cambiar hardware, lo vuelve a apagar). No cambia nada en los modelos que entran
   en la VRAM, pero sí en los híbridos (`--n-cpu-moe`), como Nemotron 3.5 Lightning, gpt-oss-120b o qwen3-30b-a3b-q8.
   Conviene activarlo antes de medir y usar el mismo `-Machine` después, o medir antes y después con nombres distintos
   para ver la diferencia.
2. **llama.cpp con CUDA** (sección 1). En la carpeta tienen que quedar `llama-server.exe` y `llama-bench.exe`.
3. **Python 3.8+** para `measure.py` (sección 1) y, opcional, **uv** para servir la página.
4. Descargar los modelos con `server\download-models.bat` (unos 135 GB con Nemotron Lightning).
5. Medir con `python tools/measure.py` o `measure.bat` y abrir la página (sección 4).
   El tiempo hasta el primer token, la VRAM y el consumo quedan como ideas en `docs/ideas.md`.
