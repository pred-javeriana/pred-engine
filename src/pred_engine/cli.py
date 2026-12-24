"""Diagnosticos de operador para ingesta y el pipeline backend L1-L4."""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from pred_engine.aumentacion.fase0 import (
    ERRORES_FASE0,
    agregar_opciones_fase0,
    configuracion_desde_argumentos,
    ejecutar_fase_0,
)
from pred_engine.comun.llm import (
    DEFAULT_MODELS,
    LlmProviderError,
    LlmTimeoutError,
    UnknownModelError,
    UnknownProviderError,
    build_llm_provider,
    format_models_help,
    normalize_provider_name,
    resolve_model,
)
from pred_engine.comun.logger import configure_json_logger, get_logger
from pred_engine.ingesta.categorizacion import (
    TopologyArtifact,
    TopologyContractError,
    TopologyMathError,
    TopologyRoutingError,
)
from pred_engine.ingesta.lector import extract_csv
from pred_engine.ingesta.salida import OutputHandoffError
from pred_engine.ingesta.sonda import SemanticAlignmentError, probe_headers
from pred_engine.optimizacion.router import PREDICTOR_FAMILIES

if TYPE_CHECKING:
    from pred_engine.forecasting.evaluaciones.veredictos import PoliticaSeleccion
    from pred_engine.pipeline import Pipeline, PipelineInput, PipelineResult

_logger = get_logger(__name__)

_ENV_KEY = {
    "gemini": ("PRED_LLM_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openai": ("PRED_LLM_API_KEY", "OPENAI_API_KEY"),
    "anthropic": ("PRED_LLM_API_KEY", "ANTHROPIC_API_KEY"),
}


def resolve_api_key(provider: str, explicit: str | None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    canonico = normalize_provider_name(provider)
    for nombre in _ENV_KEY[canonico]:
        valor = os.environ.get(nombre)
        if valor and valor.strip():
            return valor.strip()
    raise ValueError(
        "Falta API key. Pase --api-key o defina PRED_LLM_API_KEY / "
        + " / ".join(_ENV_KEY[canonico][1:])
    )


def _imprimir_topologia(artefacto: TopologyArtifact) -> None:
    print("sku_id,n_periods,n_positive,adi,cv2,sku_class")
    for m in artefacto.metrics:
        print(
            f"{m.sku_id},{m.n_periods},{m.n_positive},"
            f"{m.adi:.6f},{m.cv2:.6f},{m.sku_class}"
        )
    resumen: dict[str, int] = {}
    for m in artefacto.metrics:
        resumen[m.sku_class] = resumen.get(m.sku_class, 0) + 1
    print("sku_class_resumen:", resumen)


def _imprimir_contrato(marco, parquet: Path) -> None:
    print("contrato_1_4: accepted")
    print("parquet:", parquet)
    print("filas:", len(marco))
    print("skus:", int(marco["sku_id"].nunique()))
    print("columnas:", ",".join(str(c) for c in marco.columns))
    por_sku = (
        marco.drop_duplicates("sku_id")["sku_class"]
        .astype(str)
        .value_counts()
        .to_dict()
    )
    print("sku_class_resumen_sku:", por_sku)


def build_parser() -> argparse.ArgumentParser:
    from pred_engine.forecasting.evaluaciones.veredictos import POLITICA_INICIAL

    parser = argparse.ArgumentParser(
        prog="pred-engine",
        description=(
            "PRED - ingesta, seleccion de modelos y evaluacion retrospectiva M3."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    modelos = sub.add_parser(
        "models",
        help="Lista modelos permitidos por proveedor (tier economico)",
    )
    modelos.add_argument(
        "--provider",
        default="gemini",
        help="gemini | openai | anthropic (alias: google, gpt, claude)",
    )

    probe = sub.add_parser(
        "probe",
        help="Diagnostico LLM de cabeceras sin mutar el CSV ni ejecutar el pipeline",
    )
    probe.add_argument(
        "--csv", required=True, type=Path, help="Ruta al CSV del operador"
    )
    probe.add_argument(
        "--provider",
        default="gemini",
        help="gemini | openai | anthropic (alias: google, gpt, claude)",
    )
    probe.add_argument("--api-key", default=None, help="Clave LLM (no se registra)")
    probe.add_argument(
        "--model",
        default=None,
        help=(
            "Modelo del catalogo del proveedor. "
            f"Default: tier economico ({DEFAULT_MODELS}). "
            "Use 'pred-engine models --provider X' para ver la lista."
        ),
    )
    probe.add_argument("--data-root", type=Path, default=Path("data"))
    probe.add_argument("--timeout", type=float, default=30.0)

    ingest = sub.add_parser(
        "ingest",
        help="Diagnosticar, validar, remuestrear, clasificar, validar 1.4 y publicar",
    )
    ingest.add_argument(
        "--csv", required=True, type=Path, help="Ruta al CSV del operador"
    )
    ingest.add_argument(
        "--provider",
        default="gemini",
        help="gemini | openai | anthropic (alias: google, gpt, claude)",
    )
    ingest.add_argument("--api-key", default=None, help="Clave LLM (no se registra)")
    ingest.add_argument(
        "--model",
        default=None,
        help=(
            "Modelo del catalogo del proveedor. "
            f"Default: tier economico ({DEFAULT_MODELS}). "
            "Use 'pred-engine models --provider X' para ver la lista."
        ),
    )
    ingest.add_argument("--data-root", type=Path, default=Path("data"))
    ingest.add_argument("--timeout", type=float, default=30.0)
    ingest.add_argument(
        "--confirm-overwrite",
        action="store_true",
        help=(
            "Si raw/ ya tiene un archivo con ese nombre y contenido distinto, "
            "conservar ambos (el nuevo con el hash en el nombre) en vez de fallar"
        ),
    )

    classify = sub.add_parser(
        "classify",
        help="Motor 1.3: ADI/CV2/sku_class sobre CSV canonico o Parquet 1.2 (sin LLM)",
    )
    classify.add_argument(
        "--csv", type=Path, default=None, help="CSV con cabeceras canonicas"
    )
    classify.add_argument(
        "--parquet",
        type=Path,
        default=None,
        help="Parquet de panel diario (salida 1.2)",
    )
    classify.add_argument("--data-root", type=Path, default=Path("data"))
    classify.add_argument(
        "--confirm-overwrite",
        action="store_true",
        help=(
            "Si raw/ o processed/ ya tiene ese nombre con contenido distinto, "
            "conservar ambos (el nuevo con el hash en el nombre) en vez de fallar"
        ),
    )

    for entrada in (ingest, classify):
        origen = entrada.add_mutually_exclusive_group()
        origen.add_argument(
            "--datos-sinteticos",
            dest="datos_sinteticos",
            action="store_const",
            const=True,
            default=None,
        )
        origen.add_argument(
            "--datos-reales", dest="datos_sinteticos", action="store_const", const=False
        )
    verify = sub.add_parser(
        "verify",
        help="Releer un Parquet 1.4 y validar el contrato (sin LLM)",
    )
    verify.add_argument(
        "--parquet",
        required=True,
        type=Path,
        help="Parquet publicado en processed/",
    )
    run = sub.add_parser(
        "run",
        help="Ejecutar M0 (opcional) y el pipeline backend L1-L4",
        description=(
            "Corre L1-L4 y publica M3 en la base unica de plataforma. Con "
            "--seed-csv primero genera el panel sintetico de la Fase 0 (opciones "
            "--m0-*) y lo usa como entrada de L1. Codigos: 0 = publicada, "
            "8 = publicada con fallos aislados, 1 = error. La base de plataforma "
            "debe existir; las migraciones M3 pendientes se aplican automaticamente."
        ),
    )
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", type=Path)
    source.add_argument("--parquet", type=Path, help="Artefacto clasificado 1.4")
    source.add_argument(
        "--seed-csv", type=Path, help="Semilla de la Fase 0 (M0 -> M1 -> M2)"
    )
    run.add_argument(
        "--data-root", type=Path, default=Path(os.environ.get("PRED_DATA_ROOT", "data"))
    )
    run.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Base de plataforma existente (PRED_DB_PATH o {data-root}/pred.db)",
    )
    procedencia = run.add_mutually_exclusive_group()
    procedencia.add_argument(
        "--datos-sinteticos",
        action="store_true",
        help="Marca datos sinteticos o aumentados; --seed-csv lo activa siempre",
    )
    procedencia.add_argument(
        "--datos-reales",
        action="store_true",
        help="Declara origen real para un Parquet externo sin procedencia M1",
    )
    run.add_argument(
        "--dm-min-origins",
        type=int,
        default=POLITICA_INICIAL.n_min_dm,
        help="Minimo de origenes comunes para HLN-DM",
    )
    run.add_argument("--provider", default=None, help="Sonda semantica opcional")
    run.add_argument("--api-key", default=None)
    run.add_argument("--model", default=None)
    run.add_argument("--timeout", type=float, default=30.0)
    run.add_argument(
        "--confirm-overwrite",
        action="store_true",
        help=(
            "Si raw/ ya tiene un archivo con ese nombre y contenido distinto, "
            "conservar ambos (el nuevo con el hash en el nombre) en vez de fallar"
        ),
    )
    familias = run.add_mutually_exclusive_group()
    familias.add_argument(
        "--families",
        nargs="+",
        default=list(PREDICTOR_FAMILIES),
        choices=PREDICTOR_FAMILIES,
        help="Familias de la matriz de enrutamiento (por defecto, las cuatro)",
    )
    familias.add_argument(
        "--no-foundation",
        action="store_true",
        help=(
            "Corre sin la familia foundation (Chronos-2), para equipos sin el "
            "extra foundation o con poca memoria"
        ),
    )
    run.add_argument("--trials", type=int, default=None)
    run.add_argument("--min-train", type=int, default=40)
    run.add_argument("--horizon", type=int, default=7)
    run.add_argument("--step", type=int, default=7)
    run.add_argument("--seasonality", type=int, default=7)
    run.add_argument(
        "--metric", choices=["mae", "rmse", "smape", "mase"], default="rmse"
    )
    run.add_argument("--seed", type=int, default=0)
    run.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help=(
            "Procesos para las unidades SKU x familia de L2 y L3 y los "
            "pronosticos por SKU de L4 (por defecto, nucleos - 1)"
        ),
    )
    run.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Directorio de análisis de pronóstico (por defecto {data-root}/runs)",
    )
    run.add_argument(
        "--run-id",
        default=None,
        help=(
            "Identidad del análisis de pronóstico; por defecto se deriva de "
            "entrada y opciones"
        ),
    )
    run.add_argument(
        "--telemetry-interval",
        type=float,
        default=1.0,
        help=(
            "Segundos entre muestras de CPU y memoria por proceso en "
            "recursos.jsonl; 0 desactiva el muestreo"
        ),
    )
    m0 = run.add_argument_group("Fase 0 (solo con --seed-csv)")
    agregar_opciones_fase0(m0, prefijo="m0-")

    origen_cmd = sub.add_parser(
        "origen",
        help="Origen real o sintetico de una ingesta, sin escribir nada",
        description=(
            "Une toda declaracion conocida del origen de la ingesta (base de "
            "plataforma e informes M1, tambien de los mismos bytes publicados) y "
            "la opcional de la llamada. Imprime una linea JSON. Codigos: 0 = "
            "origen resuelto, 3 = provenance.origin_conflict, 1 = otro error."
        ),
    )
    origen_cmd.add_argument("--ingest-id", required=True, help="SHA-256 del CSV")
    declaracion = origen_cmd.add_mutually_exclusive_group()
    declaracion.add_argument(
        "--datos-sinteticos",
        dest="datos_sinteticos",
        action="store_const",
        const=True,
        default=None,
    )
    declaracion.add_argument(
        "--datos-reales", dest="datos_sinteticos", action="store_const", const=False
    )
    origen_cmd.add_argument(
        "--data-root", type=Path, default=Path(os.environ.get("PRED_DATA_ROOT", "data"))
    )
    origen_cmd.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Base de plataforma existente (PRED_DB_PATH o {data-root}/pred.db)",
    )

    telemetry = sub.add_parser(
        "telemetry",
        help=(
            "Graficar CPU, memoria y la traza de modelos de un análisis de "
            "pronóstico terminado"
        ),
        description=(
            "Lee unidades.jsonl, recursos.jsonl y corrida.json de un análisis de "
            "pronóstico y "
            "escribe un SVG con etapas, CPU, memoria (total y por proceso) y una "
            "fila por proceso con cada unidad SKU x familia coloreada por modelo."
        ),
    )
    telemetry.add_argument(
        "run_dir", type=Path, help="Directorio del análisis de pronóstico"
    )
    telemetry.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Ruta del SVG (por defecto {run_dir}/telemetria.svg)",
    )
    return parser


def _build_provider(args: argparse.Namespace):
    clave = resolve_api_key(args.provider, args.api_key)
    canonico = normalize_provider_name(args.provider)
    modelo = resolve_model(canonico, args.model)
    proveedor = build_llm_provider(canonico, clave, model=modelo)
    return canonico, modelo, proveedor


def _cmd_models(provider: str) -> int:
    canonico = normalize_provider_name(provider)
    defecto = DEFAULT_MODELS[canonico]
    print(f"Proveedor: {canonico}")
    print(f"Default (mas barato): {defecto}")
    print("Modelos permitidos:")
    print(format_models_help(canonico))
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    try:
        canonico, modelo, proveedor = _build_provider(args)
    except LlmProviderError as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 1
    except (UnknownProviderError, UnknownModelError, ValueError) as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 1

    from pred_engine.ingesta.data import RawConflictError
    from pred_engine.ingesta.pipeline import deposit_raw_csv

    try:
        crudo = deposit_raw_csv(args.csv, data_root=args.data_root)
        extraido = extract_csv(crudo, data_root=args.data_root)
        artefacto = probe_headers(extraido.frame, proveedor, timeout=args.timeout)
    except RawConflictError as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 7
    except SemanticAlignmentError as exc:
        _logger.error("%s", exc)
        print("estado: rejected")
        print("diagnostico:", exc.diagnostic_json())
        print("columnas_intactas:", list(extraido.frame.columns))
        print("filas_muestra:", extraido.row_count)
        return 0
    except LlmTimeoutError as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 4
    except LlmProviderError as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 1
    except (ValueError, FileNotFoundError) as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 1

    print("estado: accepted")
    print("proveedor:", canonico)
    print("modelo:", modelo)
    print("diagnostico:", artefacto.diagnostic.model_dump_json(ensure_ascii=False))
    print("columnas_intactas:", list(artefacto.frame.columns))
    print("filas_muestra:", extraido.row_count)
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    try:
        canonico, modelo, proveedor = _build_provider(args)
    except LlmTimeoutError as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 4
    except LlmProviderError as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 1
    except (
        UnknownProviderError,
        UnknownModelError,
        ValueError,
        FileNotFoundError,
    ) as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 1

    from pred_engine.ingesta.data import RawConflictError
    from pred_engine.ingesta.informe import ingest_csv_with_report
    from pred_engine.ingesta.pipeline import IngestResult
    from pred_engine.ingesta.validador_formato import SchemaBarrierError

    try:
        salida = ingest_csv_with_report(
            args.csv,
            provider=proveedor,
            data_root=args.data_root,
            timeout=args.timeout,
            on_conflict="keep_both" if args.confirm_overwrite else "reject",
            datos_sinteticos=args.datos_sinteticos,
        )
        if salida.error is not None:
            raise salida.error
        resultado = salida.result
        assert isinstance(resultado, IngestResult)
    except RawConflictError as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        print("informe:", salida.path, file=sys.stderr)
        return 7
    except SemanticAlignmentError as exc:
        _logger.error("%s", exc)
        print(exc.diagnostic_json(), file=sys.stderr)
        return 2
    except SchemaBarrierError as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 3
    except OutputHandoffError as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 6
    except (TopologyMathError, TopologyRoutingError, TopologyContractError) as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 5
    except LlmTimeoutError as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 4
    except LlmProviderError as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 1
    except (
        UnknownProviderError,
        UnknownModelError,
        ValueError,
        FileNotFoundError,
    ) as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 1

    print("proveedor:", canonico)
    print("modelo:", modelo)
    print(
        "diagnostico:",
        resultado.diagnostic.diagnostic.model_dump_json(ensure_ascii=False),
    )
    print("columnas_intactas:", list(resultado.diagnostic.frame.columns))
    print("filas_crudas:", resultado.source.row_count)
    print("filas_validadas:", len(resultado.validated))
    print("filas_panel_diario:", len(resultado.panel))
    _imprimir_topologia(resultado.topology)
    _imprimir_contrato(resultado.panel, resultado.parquet_path)
    print("informe:", salida.path)
    return 0


def _cmd_classify(args: argparse.Namespace) -> int:
    from pred_engine.ingesta.data import RawConflictError
    from pred_engine.ingesta.informe import ingest_csv_with_report
    from pred_engine.ingesta.pipeline import run_classify_parquet
    from pred_engine.ingesta.validador_formato import SchemaBarrierError

    if (args.csv is None) == (args.parquet is None):
        print("Pase exactamente uno de --csv o --parquet", file=sys.stderr)
        return 1
    if args.parquet is not None and args.datos_sinteticos is not None:
        print(
            "error: --datos-sinteticos/--datos-reales solo aplican con --csv",
            file=sys.stderr,
        )
        return 1
    informe = None
    try:
        if args.csv is not None:
            salida = ingest_csv_with_report(
                args.csv,
                data_root=args.data_root,
                on_conflict="keep_both" if args.confirm_overwrite else "reject",
                datos_sinteticos=args.datos_sinteticos,
            )
            informe = salida.path
            if salida.error is not None:
                raise salida.error
            assert salida.result is not None
            topologia = salida.result.topology
            destino = salida.result.parquet_path
        else:
            assert args.parquet is not None
            topologia, destino = run_classify_parquet(
                args.parquet,
                data_root=args.data_root,
                on_conflict="keep_both" if args.confirm_overwrite else "reject",
            )
    except RawConflictError as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        if informe is not None:
            print("informe:", informe, file=sys.stderr)
        return 7
    except SemanticAlignmentError as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 2
    except SchemaBarrierError as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 3
    except OutputHandoffError as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 6
    except (TopologyMathError, TopologyRoutingError, TopologyContractError) as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 5
    except (ValueError, OSError) as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 1

    print("filas_panel_diario:", len(topologia.frame))
    _imprimir_topologia(topologia)
    _imprimir_contrato(topologia.frame, destino)
    if informe is not None:
        print("informe:", informe)
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    from pred_engine.ingesta.pipeline import run_verify_parquet

    try:
        marco = run_verify_parquet(args.parquet)
    except OutputHandoffError as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 6
    except FileNotFoundError as exc:
        _logger.error("%s", exc)
        print(exc, file=sys.stderr)
        return 1

    _imprimir_contrato(marco, Path(args.parquet).expanduser().resolve())
    return 0


# Salida de ``run`` segun el estado durable de la ejecucion al cerrar L4.
_SALIDA_POR_ESTADO = {"completada": 0, "completada_con_fallos": 8, "detenida": 1}


def _estado_ejecucion(result: PipelineResult) -> str | None:
    """Estado de ``ejecuciones`` que dejo M3; ``None`` sin el validador nativo."""
    validacion = result.validation
    return (
        None if validacion is None else validacion.audit_bundle.get("estado_ejecucion")
    )


def _exit_code(result: PipelineResult) -> int:
    estado = _estado_ejecucion(result)
    if result.complete and estado is not None:
        return _SALIDA_POR_ESTADO[estado]
    if result.complete:
        validacion = result.validation
        # Una publicacion congelada conserva sus FALLO_TECNICO aunque el reintento
        # ya no falle; solo un run_id nuevo produce resultados nuevos.
        fallos_m3 = validacion is not None and (
            bool(validacion.audit_bundle.get("n_fallos", 0))
            or any(v.verdict == "FALLO_TECNICO" for v in validacion.verdicts)
        )
        return 8 if result.failures or fallos_m3 else 0
    return 8 if result.failures else 7


def diagnose_pipeline(
    pipeline: Pipeline,
    request: PipelineInput,
) -> tuple[int, dict[str, Any]]:
    """Technical adapter only; the application service owns all stage transitions."""
    from pred_engine.pipeline import summarize_run

    code, result, failed_stage = _run_pipeline(pipeline, request)
    summary = summarize_run(result)
    if failed_stage is not None:
        summary["failed_stage"] = failed_stage
    return code, summary


def _run_pipeline(
    pipeline: Pipeline, request: PipelineInput
) -> tuple[int, PipelineResult, str | None]:
    from pred_engine.pipeline import PipelineExecutionError

    try:
        result = pipeline.run(request)
    except PipelineExecutionError as exc:
        return 1, exc.result, exc.stage
    return _exit_code(result), result, None


def _next_attempt(progress_path: Path) -> int:
    """Numero del intento: 1 + los `run_started` que ya dejo este run_id."""
    if not progress_path.is_file():
        return 1
    with progress_path.open(encoding="utf-8") as handle:
        return 1 + sum(1 for line in handle if '"event": "run_started"' in line)


_RUN_SETTINGS = (
    "families",
    "trials",
    "min_train",
    "horizon",
    "step",
    "seasonality",
    "metric",
    "seed",
    "provider",
    "model",
    "datos_sinteticos",
    "dm_min_origins",
)


def _modelo_fundacional_ausente() -> str | None:
    """Carga Chronos-2 antes de la corrida: falla aqui y no en cada unidad.

    La primera carga descarga los pesos de la revision fijada a la cache de
    Hugging Face. Despues, los procesos de la corrida los leen solo de la cache:
    sin red, cada carga en linea esperaria reintentos.
    """
    from pred_engine.comun.modelos.modelos_fundacionales import (
        CHRONOS2_ZERO_SHOT,
        ModeloFundacionalNoDisponibleError,
        cargar_pipeline,
    )

    try:
        cargar_pipeline(CHRONOS2_ZERO_SHOT)
    except ModeloFundacionalNoDisponibleError as exc:
        return str(exc)
    os.environ["HF_HUB_OFFLINE"] = "1"
    return None


def _cmd_run(args: argparse.Namespace) -> int:
    from pred_engine.forecasting.persistencia_evidencia import (
        BasePlataformaError,
        abrir_base_plataforma,
    )

    if args.telemetry_interval < 0:
        print("error: --telemetry-interval debe ser >= 0", file=sys.stderr)
        return 1
    if args.no_foundation:
        args.families = [f for f in args.families if f != "foundation"]
    if "foundation" in args.families and (error := _modelo_fundacional_ausente()):
        print(
            f"error: {error}; para correr sin Chronos-2 use --no-foundation",
            file=sys.stderr,
        )
        return 1
    ruta = _ruta_base(args)
    try:
        from pred_engine.forecasting.evaluaciones.veredictos import POLITICA_INICIAL

        politica = replace(POLITICA_INICIAL, n_min_dm=args.dm_min_origins)
        if args.seed_csv is not None and args.datos_reales:
            raise ValueError("M0 genera datos sinteticos; no admite --datos-reales")
        with abrir_base_plataforma(ruta) as conn:
            return _cmd_run_con_base(args, conn, politica)
    except (BasePlataformaError, sqlite3.DatabaseError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _ruta_base(args: argparse.Namespace) -> Path:
    return Path(
        args.db_path
        or os.environ.get("PRED_DB_PATH", "").strip()
        or args.data_root / "pred.db"
    )


def _cmd_origen(args: argparse.Namespace) -> int:
    """Veredicto de solo lectura que la plataforma pide antes de encolar."""
    from pred_engine.comun.procedencia import OrigenIncompatibleError, origen_ingesta
    from pred_engine.forecasting.persistencia_evidencia import (
        BasePlataformaError,
        abrir_base_lectura,
    )

    if re.fullmatch(r"[0-9a-f]{64}", args.ingest_id) is None:
        print("error: --ingest-id debe ser un SHA-256 en minusculas", file=sys.stderr)
        return 1
    try:
        with abrir_base_lectura(_ruta_base(args)) as conn:
            origen = origen_ingesta(
                conn,
                data_root=args.data_root,
                ingesta_sha256=args.ingest_id,
                declarada=args.datos_sinteticos,
            )
    except OrigenIncompatibleError as exc:
        print(
            json.dumps(
                {"code": "provenance.origin_conflict", "detail": str(exc)},
                ensure_ascii=False,
            )
        )
        return 3
    except (BasePlataformaError, sqlite3.DatabaseError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"ingest_id": args.ingest_id, "datos_sinteticos": origen}))
    return 0


def _cmd_run_con_base(
    args: argparse.Namespace, conn: sqlite3.Connection, politica: PoliticaSeleccion
) -> int:
    from pred_engine.comun.ejecucion_paralela import (
        ESQUEMA_PROGRESO,
        emitir_evento,
        resumen_paralelismo,
    )
    from pred_engine.comun.metadatos_parquet import leer_metadatos_parquet
    from pred_engine.comun.procedencia import resolver_origen
    from pred_engine.comun.reserva import RESERVE_FRACTION
    from pred_engine.forecasting.control_reanudacion import ControladorEvaluacion
    from pred_engine.forecasting.persistencia_evidencia.referencias import (
        origen_conocido,
    )
    from pred_engine.optimizacion.router import PredictorFamily
    from pred_engine.pipeline import (
        EvaluationSettings,
        PipelineInput,
        summarize_run,
    )
    from pred_engine.pipeline_setup import build_pipeline
    from pred_engine.run_artifacts import (
        code_fingerprint,
        fijar_identidad,
        library_versions,
        run_identifier,
        sha256_file,
        write_run,
    )
    from pred_engine.run_telemetry import ResourceSampler
    from pred_engine.unit_checkpoints import UnitCheckpoints

    if args.telemetry_interval < 0:
        print("error: --telemetry-interval debe ser >= 0", file=sys.stderr)
        return 1
    csv_path = args.csv
    inputs: dict[str, Any] = {}
    try:
        if args.seed_csv is not None:
            fase0 = ejecutar_fase_0(
                args.seed_csv,
                configuracion_desde_argumentos(args, prefijo="m0-"),
                data_root=args.data_root,
                reutilizar=True,
            )
            csv_path = fase0.artefacto.path
            inputs["m0"] = {
                "seed_csv": str(Path(args.seed_csv).expanduser().resolve()),
                "artifact": str(fase0.artefacto.path),
                "rows": fase0.artefacto.row_count,
                "sha256": fase0.artefacto.sha256,
                "run_log": str(fase0.bitacora_path),
                "reused": fase0.reutilizada,
            }
        source = Path(csv_path if csv_path is not None else args.parquet)
        if args.parquet is not None:
            leer_metadatos_parquet(source)
        inputs["source"] = {
            "path": str(source.resolve()),
            "sha256": sha256_file(source),
        }
        declarada = (
            True
            if args.datos_sinteticos or args.seed_csv is not None
            else (False if args.datos_reales else None)
        )
        conocida = origen_conocido(
            conn,
            fuente_sha256=None
            if args.parquet is not None
            else inputs["source"]["sha256"],
            parquet=source,
            data_root=Path(args.data_root),
            ingesta_ref_m1=inputs["source"]["sha256"],
        )[1]
        es_sintetico = resolver_origen(conocida, declarada)
        settings = {name: getattr(args, name) for name in _RUN_SETTINGS} | {
            "datos_sinteticos": es_sintetico,
            "reserve_fraction": RESERVE_FRACTION,
            "pred_engine": library_versions().get("pred-engine", "desconocida"),
            "code": code_fingerprint(),
        }
        if type(args.workers) is not int or args.workers < 1:
            raise ValueError("workers must be a positive integer")
        provider = _build_provider(args)[2] if args.provider is not None else None
        evaluacion = EvaluationSettings(
            min_train=args.min_train,
            horizon=args.horizon,
            step=args.step,
            seasonality=args.seasonality,
            metric=args.metric,
        )
        run_id = args.run_id or run_identifier(inputs["source"]["sha256"], settings)
        runs_dir = args.runs_dir or Path(args.data_root) / "runs"
        run_dir = Path(runs_dir) / run_id
        progress_path = run_dir / "progreso.jsonl"
        pipeline = build_pipeline(
            evaluacion,
            families=cast(tuple[PredictorFamily, ...], tuple(args.families)),
            n_trials=args.trials,
            seed=args.seed,
            workers=args.workers,
            hpo_root=run_dir / "hpo",
            session=run_id,
            progress=progress_path,
            checkpoints=UnitCheckpoints(
                run_dir / "checkpoints",
                identity=json.dumps(
                    {"settings": settings, "versions": library_versions()},
                    sort_keys=True,
                ),
            ),
            validator=ControladorEvaluacion(
                conn,
                run_dir,
                run_id_m2=run_id,
                codigo_version=settings["code"],
                datos_sinteticos=es_sintetico,
                data_root=args.data_root,
                politica=politica,
                configuracion_m2=settings,
                procesos=args.workers,
                progreso=progress_path,
            ),
        )
        fijar_identidad(run_dir, inputs["source"]["sha256"], settings)
        request = PipelineInput(
            csv_path=csv_path,
            parquet_path=args.parquet,
            data_root=args.data_root,
            provider=provider,
            timeout=args.timeout,
            on_conflict="keep_both" if args.confirm_overwrite else "reject",
            datos_sinteticos=es_sintetico,
            expected_source_sha256=inputs["source"]["sha256"],
        )
        sampler = (
            ResourceSampler(run_dir / "recursos.jsonl", args.telemetry_interval)
            if args.telemetry_interval > 0
            else None
        )
    except ERRORES_FASE0 + (OSError, LlmProviderError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    started = time.time()
    # Repetir la corrida con el mismo run_id reanuda: el flujo de progreso conserva
    # los intentos anteriores y cada uno empieza con su propio `run_started`.
    run_dir.mkdir(parents=True, exist_ok=True)
    emitir_evento(
        progress_path,
        "run_started",
        schema=ESQUEMA_PROGRESO,
        run_id=run_id,
        attempt=_next_attempt(progress_path),
        workers=args.workers,
    )
    with sampler or nullcontext():
        code, result, failed_stage = _run_pipeline(pipeline, request)
    metadata = {
        "inputs": inputs,
        "settings": settings | {"workers": args.workers},
        "evaluation": {
            "aggregation": evaluacion.aggregation,
            "trim": evaluacion.trim,
        },
        "wall_seconds": round(time.time() - started, 3),
        "telemetry": sampler.summary() if sampler is not None else None,
    }
    if result.ingestion is not None:
        metadata["inputs"]["m1"] = {
            "parquet": str(result.ingestion.parquet_path),
            "rows": len(result.ingestion.panel),
            "skus": len(set(result.ingestion.panel["sku_id"].tolist())),
            "sha256": (
                result.ingestion.parquet_sha256
                if result.ingestion.parquet_sha256 is not None
                else sha256_file(result.ingestion.parquet_path)
            ),
        }
    try:
        files = write_run(
            result,
            run_dir,
            run_id=run_id,
            metadata=metadata,
            resources=sampler.path if sampler is not None else None,
            progress=progress_path,
        )
    except (OSError, ValueError) as exc:
        emitir_evento(
            progress_path, "run_finished", state="failed", exit_code=1, error=str(exc)
        )
        print(
            f"error: no se pudo persistir el análisis de pronóstico {run_id}: {exc}",
            file=sys.stderr,
        )
        return 1
    # Despues de write_run: quien lee el progreso puede fiarse de corrida.json.
    emitir_evento(
        progress_path,
        "run_finished",
        state="failed" if failed_stage is not None else "completed",
        exit_code=code,
        failed_stage=failed_stage,
        blocked_stage=result.blocked_stage,
    )
    summary = summarize_run(result)
    if failed_stage is not None:
        summary["failed_stage"] = failed_stage
    summary["run_id"] = run_id
    summary["run_dir"] = str(run_dir)
    summary["files"] = sorted(path.name for path in files.values())
    summary["wall_seconds"] = metadata["wall_seconds"]
    summary["parallelism"] = {
        stage: resumen_paralelismo(
            [u.record for u in result.units if u.stage == stage and not u.reused]
        )
        for stage in ("L2", "L3")
    }
    print(json.dumps(summary, ensure_ascii=False))
    if result.complete and _estado_ejecucion(result) == "detenida":
        print(
            f"error: el operador detuvo el análisis de pronóstico {run_id}; su "
            "ejecución sigue detenida aunque M3 terminó de publicar",
            file=sys.stderr,
        )
    return code


def _cmd_telemetry(args: argparse.Namespace) -> int:
    from pred_engine.run_chart import render_run_chart

    try:
        path = render_run_chart(args.run_dir, args.output)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_json_logger("pred_engine")
    args = build_parser().parse_args(argv)
    if args.command == "models":
        try:
            return _cmd_models(args.provider)
        except UnknownProviderError as exc:
            _logger.error("%s", exc)
            print(exc, file=sys.stderr)
            return 1
    if args.command == "probe":
        return _cmd_probe(args)
    if args.command == "ingest":
        return _cmd_ingest(args)
    if args.command == "classify":
        return _cmd_classify(args)
    if args.command == "verify":
        return _cmd_verify(args)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "origen":
        return _cmd_origen(args)
    if args.command == "telemetry":
        return _cmd_telemetry(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
