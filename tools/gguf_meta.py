"""Reads the trained context length of a model from its GGUF file (measure.py --suite long).

Only the header and the metadata are read (a few MB at most), never the weights.
Format: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
"""
import struct

# Metadata value types: struct format of the fixed-size ones
_FIJOS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_STRING, _ARRAY = 8, 9


class _Lector:
    def __init__(self, f):
        self.f = f

    def leer(self, fmt):
        tam = struct.calcsize("<" + fmt)
        datos = self.f.read(tam)
        if len(datos) != tam:
            raise ValueError("truncated GGUF file")
        return struct.unpack("<" + fmt, datos)[0]

    def texto(self):
        n = self.leer("Q")
        if n > 1 << 24:
            raise ValueError("string too long: not a valid GGUF")
        datos = self.f.read(n)
        if len(datos) != n:
            raise ValueError("truncated GGUF file")
        return datos.decode("utf-8", errors="replace")

    def valor(self, tipo):
        if tipo in _FIJOS:
            return self.leer(_FIJOS[tipo])
        if tipo == _STRING:
            return self.texto()
        if tipo == _ARRAY:
            sub, n = self.leer("I"), self.leer("Q")
            if sub in _FIJOS:                       # se salta sin leer cada elemento
                self.f.seek(struct.calcsize("<" + _FIJOS[sub]) * n, 1)
            else:
                for _ in range(n):
                    self.valor(sub)
            return None
        raise ValueError(f"unknown GGUF value type {tipo}")


def contexto_entrenado(ruta):
    """<arch>.context_length of the GGUF (e.g. 40960 for Qwen3-8B), or None if it cannot be read."""
    try:
        with open(ruta, "rb") as f:
            r = _Lector(f)
            if f.read(4) != b"GGUF" or r.leer("I") < 2:
                return None
            r.leer("Q")
            n_kv = r.leer("Q")
            arq = None
            ctx = {}
            for _ in range(n_kv):
                clave = r.texto()
                valor = r.valor(r.leer("I"))
                if clave == "general.architecture":
                    arq = valor
                elif clave.endswith(".context_length") and isinstance(valor, int):
                    ctx[clave] = valor
                if arq and f"{arq}.context_length" in ctx:
                    return ctx[f"{arq}.context_length"]
            return ctx.get(f"{arq}.context_length") if arq else None
    except (OSError, ValueError, struct.error):
        return None
