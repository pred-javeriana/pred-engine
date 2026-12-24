"""Exportador Parquet columnar hacia data/processed."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pred_engine.comun.logger import get_logger
from pred_engine.ingesta.data import (
    OnConflict,
    RawConflictError,
    RawWritePermissionError,
    ensure_data_layout,
    versioned_name,
)
from pred_engine.ingesta.lector.hashing import hash_sha256_archivo


def _esta_bajo(ruta: Path, raiz: Path) -> bool:
    try:
        ruta.expanduser().resolve().relative_to(raiz.resolve())
        return True
    except (ValueError, OSError):
        return False


def _destino_sin_conflicto(destino: Path, sha256: str, on_conflict: OnConflict) -> Path:
    """Ruta que puede recibir esos bytes sin reemplazar otro contenido."""
    if not destino.exists():
        return destino
    existente = hash_sha256_archivo(destino)
    if existente == sha256:
        return destino
    if on_conflict == "reject":
        raise RawConflictError(destino, existente, sha256)
    versionado = destino.with_name(versioned_name(destino.name, sha256))
    return _destino_sin_conflicto(versionado, sha256, "reject")


def export_parquet(
    frame: pd.DataFrame,
    destination: str | Path,
    *,
    data_root: str | Path | None = None,
    metadata: Mapping[Any, Any] | None = None,
    on_conflict: OnConflict | None = None,
) -> Path:
    """Escribe un DataFrame como Parquet comprimido con motor pyarrow.

    Con ``on_conflict``, un destino con otro contenido no se reemplaza:
    ``"reject"`` lanza ``RawConflictError`` y ``"keep_both"`` escribe bajo un
    nombre con el hash. Devuelve la ruta que quedo escrita.
    """
    logger = get_logger(__name__)
    layout = ensure_data_layout(data_root)
    destino = Path(destination)
    try:
        if destino.suffix.lower() != ".parquet":
            raise ValueError("El exportador solo escribe archivos .parquet")
        if _esta_bajo(destino, layout.raw):
            raise RawWritePermissionError(destino, "export_parquet")
        if not _esta_bajo(destino, layout.processed):
            raise ValueError(
                "El exportador solo escribe en "
                f"{layout.processed.resolve()}, no en {destino.resolve()}"
            )
        destino.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if metadata:
            meta_dict = dict(table.schema.metadata or {})
            for k, v in metadata.items():
                k_b = k.encode("utf-8") if isinstance(k, str) else k
                v_b = v.encode("utf-8") if isinstance(v, str) else v
                meta_dict[k_b] = v_b
            table = table.replace_schema_metadata(meta_dict)
        temporal = destino.with_name(f".{destino.name}.{os.getpid()}.part")
        try:
            pq.write_table(table, temporal, compression="snappy")
            if on_conflict is not None:
                destino = _destino_sin_conflicto(
                    destino, hash_sha256_archivo(temporal), on_conflict
                )
            os.replace(temporal, destino)
        finally:
            temporal.unlink(missing_ok=True)
        logger.info(
            "Exportacion Parquet completada: %s (%s filas)",
            destino,
            len(frame),
        )
        return destino
    except RawConflictError:
        raise
    except Exception:
        logger.exception("Fallo en la exportacion Parquet: %s", destino)
        raise
