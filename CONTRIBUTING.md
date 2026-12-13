# Contributing / Contribuir

**English** | [Español](#español)

Every machine adds value: desktops, laptops, mini PCs, Macs, servers, any GPU or CPU only.

## Share your results

1. Get [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) for your platform (it includes `llama-bench`) and Python 3.8+.
2. Clone or download this repo and run:

   ```bash
   python tools/measure.py --listar   # check the detected GPU, machine id and models
   python tools/measure.py            # measure (the first run downloads the models)
   ```

3. Share the file it creates, `data/machines/<your-machine>.json`, in one of two ways:
   - **Without git:** open the [Add my machine](https://github.com/aabenitez/local-llm-bench/issues/new?template=new-machine.yml)
     form and paste the whole file. A bot validates it and opens the pull request for you.
     If something is wrong, it explains what in a comment; edit the issue to retry.
   - **With git:** open a pull request with that file and `data/index.json`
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
python tools/build_index.py --comprobar
```

---

## Español

Cada equipo suma: PCs de escritorio, notebooks, mini PCs, Macs, servidores, cualquier GPU o solo CPU.

### Compartir tus resultados

1. Bajá [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) para tu sistema (incluye `llama-bench`) y tené Python 3.8 o más nuevo.
2. Cloná o descargá este repo y corré:

   ```bash
   python tools/measure.py --listar   # revisá la GPU detectada, el id del equipo y los modelos
   python tools/measure.py            # mide (la primera vez descarga los modelos)
   ```

3. Compartí el archivo que crea, `data/machines/<tu-equipo>.json`, de una de estas dos formas:
   - **Sin git:** abrí el formulario [Add my machine / Agregar mi equipo](https://github.com/aabenitez/local-llm-bench/issues/new?template=new-machine.yml)
     y pegá el archivo completo. Un bot lo valida y abre el pull request por vos.
     Si algo está mal, lo explica en un comentario; editá el issue para reintentar.
   - **Con git:** abrí un pull request con ese archivo y `data/index.json`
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
python tools/build_index.py --comprobar
```
