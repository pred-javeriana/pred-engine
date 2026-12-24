"""Composicion de sonda → barrera → remuestreo → topologia → contrato 1.4 → parquet."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd

from pred_engine.comun.exclusiones import SkuExclusion
from pred_engine.comun.llm import LlmProvider
from pred_engine.comun.logger import get_logger, log_ingestion_event
from pred_engine.comun.modelos import CANONICAL_FIELDS
from pred_engine.comun.reserva import ReserveCut
from pred_engine.ingesta.categorizacion import (
    TopologyArtifact,
    classify_daily_panel,
    select_canonical_columns,
)
from pred_engine.ingesta.continuidad import resample_daily
from pred_engine.ingesta.data import (
    DepositResult,
    OnConflict,
    deposit_raw,
    ensure_data_layout,
)
from pred_engine.ingesta.lector import (
    ExtractionArtifact,
    extract_csv,
)
from pred_engine.ingesta.salida import (
    evaluar_precondiciones_y_exclusiones,
    publish_classified_panel,
    read_classified_parquet,
    read_classified_parquet_with_sha256,
    read_classified_publication,
)
from pred_engine.ingesta.sonda import (
    DiagnosticArtifact,
    SemanticAlignmentError,
    probe_headers,
)
from pred_engine.ingesta.validador_formato import (
    SchemaBarrierError,
    validate_aligned_frame,
)

_logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class IngestResult:
    """Artefacto de una corrida 1.2+1.3+1.4 (panel con sku_class publicado)."""

    source: ExtractionArtifact
    diagnostic: DiagnosticArtifact
    validated: pd.DataFrame
    panel: pd.DataFrame
    topology: TopologyArtifact
    parquet_path: Path
    deposit: DepositResult | None = None


@dataclass(frozen=True, slots=True)
class CsvIngestResult:
    """Artefacto de la ruta canonica (CSV con cabeceras canonicas, sin LLM)."""

    source_sha256: str
    row_count: int
    deposit: DepositResult
    validated_rows: int
    panel_rows: int
    topology: TopologyArtifact
    parquet_path: Path


def deposit_raw_csv(source: str | Path, *, data_root: str | Path | None = None) -> Path:
    """Copia el CSV del operador a raw/ y devuelve su ruta.

    Nunca sobrescribe: un archivo distinto con el mismo nombre lanza
    ``RawConflictError``. Para conservar ambos use ``deposit_raw``.
    """
    return deposit_raw(source, data_root=data_root, on_conflict="reject").path


def _clasificar_panel_diario(
    panel: pd.DataFrame,
    corte: ReserveCut | None = None,
    exclusions: tuple[SkuExclusion, ...] = (),
) -> TopologyArtifact:
    """Gate de demanda positiva y clasificador real de 1.3 (sin stub)."""
    if corte is None:
        admitido, corte_calc, exclusiones_calc = evaluar_precondiciones_y_exclusiones(
            panel
        )
        topologia = classify_daily_panel(admitido, corte=corte_calc)
        return replace(topologia, reserve=corte_calc, exclusions=exclusiones_calc)
    topologia = classify_daily_panel(panel, corte=corte)
    return replace(topologia, reserve=corte, exclusions=exclusions)


def _publicar_handoff(
    panel_diario: pd.DataFrame,
    topologia: TopologyArtifact,
    destino: Path,
    *,
    data_root: Path,
    file_hash: str,
    mensaje: str,
    reserve: ReserveCut,
    exclusions: tuple[SkuExclusion, ...] = (),
    on_conflict: OnConflict,
    panel_propio: Path | None,
) -> Path:
    """Preserva, valida el contrato 1.4 y persiste el Parquet.

    Solo reemplaza ``panel_propio``, el panel que ya pertenece a esta entrada; el
    de otra entrada con el mismo nombre se trata segun ``on_conflict``.
    """
    propio = panel_propio is not None and panel_propio.resolve() == destino.resolve()
    escrito = publish_classified_panel(
        topologia.frame,
        destino,
        data_root=data_root,
        daily_panel=panel_diario,
        reserve=reserve,
        exclusions=exclusions,
        on_conflict=None if propio else on_conflict,
    )
    log_ingestion_event(
        _logger,
        mensaje,
        file_hash=file_hash,
        row_count=int(len(topologia.frame)),
    )
    return escrito


def run_semantic_pipeline(
    frame: pd.DataFrame,
    provider: LlmProvider,
    *,
    timeout: float = 30.0,
) -> tuple[DiagnosticArtifact, pd.DataFrame, pd.DataFrame, TopologyArtifact]:
    """Puro respecto a filesystem: sonda → canonico → barrera → panel → topologia."""
    diagnostico = probe_headers(frame, provider, timeout=timeout)
    canonico = select_canonical_columns(diagnostico.frame)
    validado = validate_aligned_frame(canonico)
    panel = resample_daily(validado)
    topologia = _clasificar_panel_diario(panel)
    admitido = panel.loc[
        ~panel["sku_id"].astype("string").isin([e.sku_id for e in topologia.exclusions])
    ]
    return diagnostico, validado, admitido, topologia


def _leer_csv_canonico(ruta: Path) -> pd.DataFrame:
    """Lee el CSV como texto y rechaza lo que no es UTF-8, CSV o canonico."""
    try:
        marco = pd.read_csv(
            ruta,
            dtype=str,
            parse_dates=False,
            keep_default_na=False,
            encoding="utf-8",
        )
    except UnicodeDecodeError as exc:
        raise SchemaBarrierError(
            "el archivo no esta codificado en UTF-8; guardelo como CSV UTF-8"
        ) from exc
    except pd.errors.ParserError as exc:
        raise SchemaBarrierError(
            f"el archivo no se puede leer como CSV: {exc}"
        ) from exc
    faltan = [c for c in CANONICAL_FIELDS if c not in marco.columns]
    if faltan:
        raise SemanticAlignmentError(
            f"faltan columnas canonicas {faltan}; "
            f"cabecera encontrada {[str(c) for c in marco.columns]}"
        )
    return marco


def ingest_canonical_csv(
    csv_path: str | Path,
    *,
    data_root: str | Path | None = None,
    on_conflict: OnConflict = "reject",
    panel_propio: Path | None = None,
) -> CsvIngestResult:
    """Deposita y clasifica un CSV con cabeceras canonicas (extras permitidas). Sin LLM.

    Deposita en raw/ igual que ``run_ingest`` y devuelve el hash de la fuente.
    ``panel_propio`` es el Parquet que esta misma fuente ya publico: es el unico
    de processed/ que se puede reemplazar con otro contenido.
    """
    layout = ensure_data_layout(data_root)
    deposito = deposit_raw(csv_path, data_root=layout.root, on_conflict=on_conflict)
    marco = _leer_csv_canonico(deposito.path)
    canonico = select_canonical_columns(marco)
    validado = validate_aligned_frame(canonico)
    panel = resample_daily(validado)
    topologia = _clasificar_panel_diario(panel)
    admitido = panel.loc[
        ~panel["sku_id"].astype("string").isin([e.sku_id for e in topologia.exclusions])
    ]
    destino = layout.processed / f"{deposito.path.stem}.parquet"
    assert topologia.reserve is not None
    destino = _publicar_handoff(
        admitido,
        topologia,
        destino,
        data_root=layout.root,
        file_hash=deposito.sha256,
        mensaje="Handoff 1.4 desde CSV completado",
        reserve=topologia.reserve,
        exclusions=topologia.exclusions,
        on_conflict=on_conflict,
        panel_propio=panel_propio,
    )
    return CsvIngestResult(
        source_sha256=deposito.sha256,
        row_count=len(marco),
        deposit=deposito,
        validated_rows=len(validado),
        panel_rows=len(topologia.frame),
        topology=topologia,
        parquet_path=destino,
    )


def run_classify_csv(
    csv_path: str | Path,
    *,
    data_root: str | Path | None = None,
) -> tuple[TopologyArtifact, Path]:
    """Clasifica un CSV con cabeceras canonicas (extras permitidas). Sin LLM."""
    resultado = ingest_canonical_csv(csv_path, data_root=data_root)
    return resultado.topology, resultado.parquet_path


def run_classify_parquet(
    parquet_path: str | Path,
    *,
    data_root: str | Path | None = None,
    on_conflict: OnConflict = "reject",
) -> tuple[TopologyArtifact, Path]:
    """Reclasifica un artefacto 1.4 publicado con su corte almacenado. Sin LLM.

    Otro panel del mismo nombre en processed/ no se reemplaza: ``"reject"`` lanza
    ``RawConflictError`` y ``"keep_both"`` publica con el hash en el nombre.
    """
    layout = ensure_data_layout(data_root)
    origen = Path(parquet_path).expanduser().resolve()
    # Filas, huella, corte y exclusiones salen de una sola lectura del archivo.
    publicacion = read_classified_publication(origen)
    meta = publicacion.metadata
    canonico = select_canonical_columns(publicacion.frame)
    topologia = _clasificar_panel_diario(
        canonico, corte=meta.reserve, exclusions=meta.exclusions
    )
    destino = _publicar_handoff(
        canonico,
        topologia,
        layout.processed / f"{origen.stem}.parquet",
        data_root=layout.root,
        file_hash=publicacion.sha256,
        mensaje="Handoff 1.4 desde Parquet completado",
        reserve=meta.reserve,
        exclusions=meta.exclusions,
        on_conflict=on_conflict,
        panel_propio=origen,
    )
    return topologia, destino


def run_verify_parquet(parquet_path: str | Path) -> pd.DataFrame:
    """Relee un Parquet publicado y valida el contrato 1.4. No escribe."""
    return read_classified_parquet(parquet_path)


def run_verify_parquet_with_sha256(
    parquet_path: str | Path,
) -> tuple[pd.DataFrame, str]:
    """``run_verify_parquet`` con el SHA-256 de los bytes que se leyeron."""
    return read_classified_parquet_with_sha256(parquet_path)


def run_ingest(
    csv_path: str | Path,
    provider: LlmProvider,
    *,
    data_root: str | Path | None = None,
    timeout: float = 30.0,
    on_conflict: OnConflict = "reject",
    panel_propio: Path | None = None,
) -> IngestResult:
    """Deposita, extrae (1.1), diagnostica (1.2), clasifica (1.3) y publica (1.4)."""
    layout = ensure_data_layout(data_root)
    deposito = deposit_raw(csv_path, data_root=layout.root, on_conflict=on_conflict)
    crudo = deposito.path
    extraido = extract_csv(crudo, data_root=layout.root)
    diagnostico, validado, panel, topologia = run_semantic_pipeline(
        extraido.frame,
        provider,
        timeout=timeout,
    )
    destino = layout.processed / f"{crudo.stem}.parquet"
    assert topologia.reserve is not None
    destino = _publicar_handoff(
        panel,
        topologia,
        destino,
        data_root=layout.root,
        file_hash=extraido.sha256,
        mensaje="Pipeline 1.4 completado",
        reserve=topologia.reserve,
        exclusions=topologia.exclusions,
        on_conflict=on_conflict,
        panel_propio=panel_propio,
    )
    return IngestResult(
        source=extraido,
        diagnostic=diagnostico,
        validated=validado,
        panel=topologia.frame,
        topology=topologia,
        parquet_path=destino,
        deposit=deposito,
    )
