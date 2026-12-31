# Contributing / Contribuir

**English** | [Español](#español)

Every machine adds value: desktops, laptops, mini PCs, Macs, servers, any GPU or CPU only.

## Share your results

The shortest way, step by step for Windows, Linux and macOS: [Add your PC](https://localllmbench.io/#join). It uses the control panel
(`tools/panel.py`), and its *Publish on the server* button sends the results only if you accept. To add them to this repo instead:

1. Get [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) for your platform (it includes `llama-bench`) and Python 3.8+.
2. Clone or download this repo and run:

   ```bash
   python tools/measure.py --list   # check the detected GPU, machine id and models
   python tools/measure.py            # measure (the first run downloads the models)
   ```

3. Share the results in one of two ways:
   - **Without git:** open the [Add my machine](https://github.com/aabenitez/local-llm-bench/issues/new?template=new-machine.yml)
     form and paste the whole content of `<your-machine>.share.json`. At the end, `measure.py` prints its path
     (`results/quick/<date>_<machine>/`): it has your machine card and only that run's measurements, so it fits in an issue
     even after many runs. A bot validates it and opens the pull request for you.
     If something is wrong, it explains what in a comment; edit the issue to retry.
     If a single run is too big for an issue (more than 65,536 characters, for example many models with `--suite all`),
     `measure.py` warns you: use a pull request or measure fewer models per run.
   - **With git:** open a pull request with `data/machines/<your-machine>.json` and `data/index.json`
     (run `python tools/build_index.py` first).

By sharing results you agree to publish them under [CC BY 4.0](LICENSE-DATA); code contributions are accepted under the [MIT License](LICENSE).

Measurements are only comparable if they use the same parameters, so please keep the defaults
(`-fa on -p 512 -n 128 -d 0,4096,16384 -r 5`). If your machine is already in the repo, new runs are added
as `run` 2, 3… and the page shows the average.

## Other contributions

Bug reports, support for more hardware, translations (`data/translations.json` and the texts in `index.html`)
and new models in `models.txt` are welcome. Before a pull request that changes code, run:

```bash
python -m unittest discover -s tools -v
python tools/build_index.py --check
```

---

## Español

Cada equipo suma: PCs de escritorio, notebooks, mini PCs, Macs, servidores, cualquier GPU o solo CPU.

### Compartir tus resultados

Lo más corto, paso a paso para Windows, Linux y macOS: [Sumá tu PC](https://localllmbench.io/#join). Usa el panel de control
(`tools/panel.py`), y su botón *Publicar en el servidor* manda los resultados solo si aceptás. Para sumarlos a este repo:

1. Bajá [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) para tu sistema (incluye `llama-bench`) y tené Python 3.8 o más nuevo.
2. Cloná o descargá este repo y corré:

   ```bash
   python tools/measure.py --list   # revisá la GPU detectada, el id del equipo y los modelos
   python tools/measure.py            # mide (la primera vez descarga los modelos)
   ```

3. Compartí los resultados de una de estas dos formas:
   - **Sin git:** abrí el formulario [Add my machine / Agregar mi equipo](https://github.com/aabenitez/local-llm-bench/issues/new?template=new-machine.yml)
     y pegá todo el contenido de `<tu-equipo>.share.json`. Al terminar, `measure.py` muestra dónde está
     (`results/quick/<fecha>_<equipo>/`): tiene la ficha del equipo y solo las mediciones de esa corrida, así que entra en
     un issue aunque hayas medido muchas veces. Un bot lo valida y abre el pull request por vos.
     Si algo está mal, lo explica en un comentario; editá el issue para reintentar.
     Si una sola corrida no entra en un issue (más de 65.536 caracteres, por ejemplo muchos modelos con `--suite all`),
     `measure.py` te avisa: usá un pull request o medí menos modelos por corrida.
   - **Con git:** abrí un pull request con `data/machines/<tu-equipo>.json` y `data/index.json`
     (antes corré `python tools/build_index.py`).

Al compartir resultados aceptás publicarlos bajo [CC BY 4.0](LICENSE-DATA); las contribuciones de código se aceptan bajo la [licencia MIT](LICENSE).

Las mediciones solo se pueden comparar si usan los mismos parámetros, así que conviene dejar los valores por defecto
(`-fa on -p 512 -n 128 -d 0,4096,16384 -r 5`). Si tu equipo ya está en el repo, las corridas nuevas se suman
como `run` 2, 3… y la página muestra el promedio.

### Otras contribuciones

Reportes de errores, soporte para más hardware, traducciones (`data/translations.json` y los textos de `index.html`)
y modelos nuevos en `models.txt` son bienvenidos. Antes de un pull request que cambie código, corré:

```bash
python -m unittest discover -s tools -v
python tools/build_index.py --check
```
