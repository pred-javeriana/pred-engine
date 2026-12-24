"""Extractor CSV pasivo: lee crudo sin inferir tipos ni fechas."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pred_engine.comun.logger import get_logger, log_ingestion_event
from pred_engine.ingesta.data import ensure_data_layout, raw_read_only_guard
from pred_engine.ingesta.lector.hashing import hash_sha256_archivo


@dataclass(frozen=True, slots=True)
class ExtractionArtifact:
    """Contrato inmutable de una extraccion pasiva."""

    frame: pd.DataFrame
    sha256: str
    row_count: int
    source_path: Path


class ArchivoNoCsvError(ValueError):
    """El archivo a extraer no tiene extension .csv."""


class RutaFueraDeRawError(ValueError):
    """El archivo a extraer no esta bajo la carpeta de datos crudos."""


class ArchivoNoUtf8Error(ValueError):
    """El CSV no esta codificado en UTF-8."""


def leer_csv_como_texto(origen: str | Path) -> pd.DataFrame:
    """Lee un CSV UTF-8 sin inferencia de fechas ni coercion numerica."""
    try:
        return pd.read_csv(
            origen,
            dtype=str,
            parse_dates=False,
            keep_default_na=False,
            encoding="utf-8",
        )
    except UnicodeDecodeError as exc:
        raise ArchivoNoUtf8Error(
            "el archivo no esta codificado en UTF-8; guardelo como CSV UTF-8"
        ) from exc


def _assert_extension_csv(origen: Path) -> None:
    if origen.suffix.lower() != ".csv":
        raise ArchivoNoCsvError("La extraccion pasiva solo admite archivos .csv")


def comprobar_csv(source: str | Path) -> None:
    """Falla como fallaria ``extract_csv`` por el contenido, sin escribir nada."""
    origen = Path(source).expanduser()
    _assert_extension_csv(origen)
    leer_csv_como_texto(origen)


def _assert_csv_bajo_raw(origen: Path, raw_root: Path) -> None:
    _assert_extension_csv(origen)
    try:
        origen.expanduser().resolve().relative_to(raw_root.resolve())
    except ValueError as exc:
        raise RutaFueraDeRawError(
            f"La extraccion pasiva solo lee desde {raw_root.resolve()}"
        ) from exc


def extract_csv(
    source: str | Path,
    *,
    data_root: str | Path | None = None,
) -> ExtractionArtifact:
    """Lee un CSV crudo y devuelve el marco mas el hash SHA-256 del archivo."""
    logger = get_logger(__name__)
    layout = ensure_data_layout(data_root)
    origen = Path(source)
    try:
        _assert_csv_bajo_raw(origen, layout.raw)
        with raw_read_only_guard(layout.raw):
            sha = hash_sha256_archivo(origen)
            marco = leer_csv_como_texto(origen)
        n_filas = int(len(marco))
        log_ingestion_event(
            logger,
            "Extraccion CSV pasiva completada",
            file_hash=sha,
            row_count=n_filas,
        )
        return ExtractionArtifact(
            frame=marco,
            sha256=sha,
            row_count=n_filas,
            source_path=origen.resolve(),
        )
    except (ValueError, OSError) as exc:
        # Entrada o archivo rechazado: basta la causa, sin traza.
        logger.error("Fallo en la extraccion CSV pasiva: %s: %s", origen, exc)
        raise
    except Exception:
        logger.exception("Fallo en la extraccion CSV pasiva: %s", origen)
        raise
