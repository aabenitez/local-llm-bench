"""Finds the best --n-cpu-moe for a hybrid MoE model on this machine (measure.py --tune-moe).

--n-cpu-moe N keeps the MoE experts of the first N layers on the CPU and system RAM. The
lower N is, the more of the model runs on the GPU and the faster it goes, as long as it
fits in VRAM. The value in models.txt is a starting estimate: the best one depends on the
GPU, what else is using VRAM and the llama.cpp version.

The search runs short llama-bench probes at the deepest context of the measurement (the
moment that needs the most VRAM) and looks for the lowest N that fits with a margin. It
does not trust a clean exit alone: on Windows the NVIDIA driver can spill VRAM into
shared system memory instead of failing, which works but is much slower. That is why it
also looks at the peak VRAM sampled with nvidia-smi.

This file only has the logic (no llama-bench): measure.py passes the probe function.
"""

MARGEN_MIB = 512        # VRAM that must stay free per GPU at the peak
TOPE = 128              # more layers than any model in models.txt: past this, it gives up


def valor(args):
    """The -ncmoe / --n-cpu-moe value in a list of flags, or None."""
    for i, x in enumerate(args):
        if x in ("-ncmoe", "--n-cpu-moe") and i + 1 < len(args):
            try:
                return int(args[i + 1])
            except ValueError:
                return None
    return None


def con_valor(args, n):
    """Copy of the flags with -ncmoe / --n-cpu-moe set to n (keeps the flag name used)."""
    out = list(args)
    for i, x in enumerate(out):
        if x in ("-ncmoe", "--n-cpu-moe") and i + 1 < len(out):
            out[i + 1] = str(n)
    return out


def con_valor_txt(texto, n):
    """Same as con_valor for the text of models.txt (used by the server suite)."""
    return " ".join(con_valor((texto or "").split(), n))


def cabe(codigo, pico_mib, total_mib, n_gpus=1, margen_mib=MARGEN_MIB):
    """A probe fits if llama-bench ended well and the peak VRAM left the margin free.

    Without telemetry (pico_mib or total_mib None) only the exit code counts."""
    if codigo != 0:
        return False
    if pico_mib is None or not total_mib:
        return True
    return pico_mib <= total_mib - margen_mib * n_gpus


def buscar(probar, inicial, tope=TOPE, minimo=0):
    """Lowest N in [minimo, tope] for which probar(N) fits, assuming a higher N always fits too.

    probar(n) returns True if it fits. Starts at 'inicial' (the models.txt value): if it
    fits, it bisects downwards; if not, it doubles upwards until something fits.
    'minimo' is a lower bound already known (with --suite long, the N found for the previous,
    shorter context: a longer context never needs a lower N), so nothing below it is probed.
    Returns (best N or None, {N: fits}) with every probe made, in order."""
    hechas = {}

    def p(n):
        if n not in hechas:
            hechas[n] = bool(probar(n))
        return hechas[n]

    minimo = max(0, min(int(minimo), tope))
    inicial = max(minimo, min(int(inicial), tope))
    if p(inicial):
        malo, bueno = minimo - 1, inicial  # malo: highest N known not to fit (minimo - 1 = none)
    else:
        malo, bueno = inicial, None
        while bueno is None:
            if malo >= tope:
                return None, hechas
            n = min(tope, max(malo + 1, malo * 2))
            if p(n):
                bueno = n
            else:
                malo = n
    while bueno - malo > 1:
        medio = (malo + bueno) // 2
        if p(medio):
            bueno = medio
        else:
            malo = medio
    return bueno, hechas
