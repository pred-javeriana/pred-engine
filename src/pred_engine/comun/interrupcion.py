"""Salida comun de los puntos de entrada cuando el operador pulsa Ctrl-C."""

from __future__ import annotations

import sys
from typing import Final

# Convencion de shell: 128 + SIGINT (2).
CODIGO_INTERRUPCION: Final = 130


def informar_interrupcion() -> int:
    """Avisa en stderr con una sola linea y devuelve el codigo de salida."""
    print("interrumpido por el operador (Ctrl-C)", file=sys.stderr)
    return CODIGO_INTERRUPCION
