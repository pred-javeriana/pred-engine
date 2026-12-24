"""CLI: diagnostico ok, fail-closed, catalogo y clave ausente en stdout."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pred_engine import cli
from pred_engine.aumentacion import fase0
from pred_engine.comun.llm import LlmProviderError
from pred_engine.pipeline import Pipeline
from tests._plataforma import crear_base_plataforma


class FakeLlmProvider:
    def complete(self, prompt: str, *, temperature: float, timeout: float) -> str:
        return json.dumps(
            {
                "status": "accepted",
                "diagnostic": [
                    {
                        "field": "schema",
                        "severity": "info",
                        "message": "Cabeceras canonicas presentes",
                        "action": None,
                    }
                ],
            }
        )


class Http503LlmProvider:
    def complete(self, prompt: str, *, temperature: float, timeout: float) -> str:
        raise LlmProviderError(
            "El proveedor LLM respondio HTTP 503",
            status_code=503,
        )


def test_models_lista_gemini_3_5_flash(capsys: pytest.CaptureFixture[str]) -> None:
    codigo = cli.main(["models", "--provider", "gemini"])
    assert codigo == 0
    salida = capsys.readouterr().out
    assert "gemini-3.5-flash" in salida
    assert "gemini-2.5-flash-lite" in salida
    assert "default" in salida.lower() or "Default" in salida


def test_models_proveedor_invalido() -> None:
    assert cli.main(["models", "--provider", "cohere"]) == 1


def test_ingest_rechaza_modelo_fuera_de_catalogo(tmp_path: Path) -> None:
    csv = tmp_path / "mini.csv"
    csv.write_text("Date,Item_ID\n2024-10-01,1\n", encoding="utf-8")
    codigo = cli.main(
        [
            "ingest",
            "--csv",
            str(csv),
            "--provider",
            "gemini",
            "--api-key",
            "test-key",
            "--model",
            "gemini-ultra-falso",
            "--data-root",
            str(tmp_path / "data"),
        ]
    )
    assert codigo == 1


def test_cli_ingest_con_proveedor_inyectado(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    csv = tmp_path / "mini.csv"
    csv.write_text(
        "sku_id,timestamp,demand_qty,lead_time_days\n"
        "105,2024-10-01,108,17\n"
        "105,2024-10-04,50,17\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        cli,
        "build_llm_provider",
        lambda *args, **kwargs: FakeLlmProvider(),
    )
    codigo = cli.main(
        [
            "ingest",
            "--csv",
            str(csv),
            "--provider",
            "gemini",
            "--api-key",
            "test-key",
            "--data-root",
            str(tmp_path / "data"),
        ]
    )
    assert codigo == 0
    salida = capsys.readouterr().out
    assert "no-se-debe-imprimir" not in salida
    assert "filas_panel_diario" in salida
    assert "diagnostico:" in salida
    assert "sku_class_resumen" in salida


def test_cli_sin_clave_falla(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PRED_LLM_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    csv = tmp_path / "mini.csv"
    csv.write_text("Date,Item_ID\n2024-10-01,1\n", encoding="utf-8")
    codigo = cli.main(
        ["ingest", "--csv", str(csv), "--data-root", str(tmp_path / "data")]
    )
    assert codigo == 1


def test_cli_error_http_llm_sale_limpio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    csv = tmp_path / "mini.csv"
    csv.write_text(
        "sku_id,timestamp,demand_qty,lead_time_days\n105,2024-10-01,108,17\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        cli,
        "build_llm_provider",
        lambda *args, **kwargs: Http503LlmProvider(),
    )
    codigo = cli.main(
        [
            "ingest",
            "--csv",
            str(csv),
            "--provider",
            "gemini",
            "--api-key",
            "test-key",
            "--data-root",
            str(tmp_path / "data"),
        ]
    )
    assert codigo == 1
    err = capsys.readouterr().err
    assert "503" in err
    assert "Traceback" not in err


def test_cli_classify_csv_sin_llm(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = tmp_path / "mini.csv"
    csv.write_text(
        "sku_id,timestamp,demand_qty,lead_time_days,Item_Name\n"
        "105,2024-10-01,108,17,Ventilator\n"
        "105,2024-10-04,50,17,Ventilator\n",
        encoding="utf-8",
    )
    codigo = cli.main(
        [
            "classify",
            "--csv",
            str(csv),
            "--data-root",
            str(tmp_path / "data"),
        ]
    )
    assert codigo == 0
    salida = capsys.readouterr().out
    assert "intermittent" in salida
    assert "sku_class_resumen" in salida
    assert "contrato_1_4: accepted" in salida
    assert "Ventilator" not in salida


def test_cli_classify_exige_una_fuente(capsys: pytest.CaptureFixture[str]) -> None:
    codigo = cli.main(["classify", "--data-root", "data"])
    assert codigo == 1
    assert "exactamente uno" in capsys.readouterr().err


@pytest.mark.parametrize("entrada", ["csv", "parquet"])
def test_cli_classify_data_root_archivo_sale_1_sin_traza(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], entrada: str
) -> None:
    csv = tmp_path / "mini.csv"
    csv.write_text(
        "sku_id,timestamp,demand_qty,lead_time_days\n"
        "105,2024-10-01,108,17\n"
        "105,2024-10-04,50,17\n",
        encoding="utf-8",
    )
    if entrada == "csv":
        fuente = ["--csv", str(csv)]
    else:
        origen = tmp_path / "origen"
        assert (
            cli.main(["classify", "--csv", str(csv), "--data-root", str(origen)]) == 0
        )
        fuente = ["--parquet", str(origen / "processed" / "mini.parquet")]
    bloqueado = tmp_path / "bloqueado"
    bloqueado.write_text("archivo existente\n", encoding="utf-8")
    capsys.readouterr()

    codigo = cli.main(["classify", *fuente, "--data-root", str(bloqueado)])

    assert codigo == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "bloqueado" in err
    assert bloqueado.read_text(encoding="utf-8") == "archivo existente\n"


def test_cli_verify_parquet_publicado(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = tmp_path / "mini.csv"
    csv.write_text(
        "sku_id,timestamp,demand_qty,lead_time_days\n"
        "105,2024-10-01,108,17\n"
        "105,2024-10-04,50,17\n",
        encoding="utf-8",
    )
    raiz = tmp_path / "data"
    assert cli.main(["classify", "--csv", str(csv), "--data-root", str(raiz)]) == 0
    parquet = raiz / "processed" / "mini.parquet"
    codigo = cli.main(["verify", "--parquet", str(parquet)])
    assert codigo == 0
    salida = capsys.readouterr().out
    assert "contrato_1_4: accepted" in salida
    assert "skus: 1" in salida


def test_cli_classify_sku_sin_demanda_sale_6(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = tmp_path / "ceros.csv"
    csv.write_text(
        "sku_id,timestamp,demand_qty,lead_time_days\n"
        "105,2024-10-01,0,17\n"
        "105,2024-10-02,0,17\n",
        encoding="utf-8",
    )
    codigo = cli.main(
        ["classify", "--csv", str(csv), "--data-root", str(tmp_path / "data")]
    )
    assert codigo == 6
    assert "sin demanda" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("etiquetas", "codigo_esperado"),
    [(lambda clase: clase, 0), (lambda clase: clase.encode(), 6)],
    ids=["texto", "bytes"],
)
def test_cli_verify_parquet_rechaza_sku_class_binaria(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    etiquetas: Callable[[str], object],
    codigo_esperado: int,
) -> None:
    csv = tmp_path / "mini.csv"
    csv.write_text(
        "sku_id,timestamp,demand_qty,lead_time_days\n"
        "105,2024-10-01,108,17\n"
        "105,2024-10-04,50,17\n",
        encoding="utf-8",
    )
    raiz = tmp_path / "data"
    assert cli.main(["classify", "--csv", str(csv), "--data-root", str(raiz)]) == 0
    publicado = raiz / "processed" / "mini.parquet"
    corte = pq.read_schema(publicado).metadata[b"pred_engine"]
    panel = pd.read_parquet(publicado)
    panel["sku_class"] = pd.Series(
        [etiquetas(str(clase)) for clase in panel["sku_class"]], dtype=object
    )
    externo = tmp_path / "externo.parquet"
    tabla = pa.Table.from_pandas(panel)
    pq.write_table(
        tabla.replace_schema_metadata(
            {**(tabla.schema.metadata or {}), b"pred_engine": corte}
        ),
        externo,
    )
    capsys.readouterr()

    codigo = cli.main(["verify", "--parquet", str(externo)])

    assert codigo == codigo_esperado
    if codigo_esperado:
        assert "violacion Pydantic en fila 0" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("columna", "mensaje"),
    [
        ("sku_id", "sku_id debe ser String"),
        ("sku_class", "sku_class admite solo"),
    ],
)
def test_cli_verify_parquet_bytes_no_utf8_sale_6(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    columna: str,
    mensaje: str,
) -> None:
    csv = tmp_path / "mini.csv"
    csv.write_text(
        "sku_id,timestamp,demand_qty,lead_time_days\n"
        "105,2024-10-01,108,17\n"
        "105,2024-10-04,50,17\n",
        encoding="utf-8",
    )
    raiz = tmp_path / "data"
    assert cli.main(["classify", "--csv", str(csv), "--data-root", str(raiz)]) == 0
    publicado = raiz / "processed" / "mini.parquet"
    corte = pq.read_schema(publicado).metadata[b"pred_engine"]
    tabla = pq.read_table(publicado)
    # Columna binaria sin metadatos pandas: pyarrow la entrega como bytes.
    tabla = tabla.set_column(
        tabla.schema.get_field_index(columna),
        pa.field(columna, pa.binary()),
        pa.array([b"\xff\xfe"] * tabla.num_rows, type=pa.binary()),
    ).replace_schema_metadata({b"pred_engine": corte})
    externo = tmp_path / "externo.parquet"
    pq.write_table(tabla, externo)
    capsys.readouterr()

    codigo = cli.main(["verify", "--parquet", str(externo)])

    assert codigo == 6
    error = capsys.readouterr().err
    assert mensaje in error
    assert "Traceback" not in error


@pytest.mark.parametrize(
    ("filas", "codigo_esperado", "codigo_error"),
    [
        pytest.param("", 3, "ingest.schema_barrier", id="vacio"),
        pytest.param(
            "105,2024-10-01,5,3\n106,2024-10-01,2,3\n",
            6,
            "handoff.precondition",
            id="un-dia",
        ),
    ],
)
def test_cli_classify_entrada_vacia_o_de_un_dia_sale_tipado_sin_publicar(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    filas: str,
    codigo_esperado: int,
    codigo_error: str,
) -> None:
    csv = tmp_path / "borde.csv"
    csv.write_text("sku_id,timestamp,demand_qty,lead_time_days\n" + filas)
    raiz = tmp_path / "data"

    codigo = cli.main(["classify", "--csv", str(csv), "--data-root", str(raiz)])

    assert codigo == codigo_esperado
    assert "Traceback" not in capsys.readouterr().err
    assert not list((raiz / "processed").glob("*.parquet"))
    (informe,) = (raiz / "ingestas").glob("*.json")
    datos = json.loads(informe.read_text(encoding="utf-8"))
    assert datos["status"] == "failed"
    assert datos["error"]["code"] == codigo_error
    assert datos["published"] is None
    assert datos["reserve"] is None


_FIXTURE_SEMILLA = Path(__file__).parent / "fixtures" / "semilla_inventario.csv"


def _args_run_base(raiz: Path, db: Path, run_id: str) -> list[str]:
    return [
        "run",
        "--seed-csv",
        str(_FIXTURE_SEMILLA),
        "--data-root",
        str(raiz),
        "--db-path",
        str(db),
        "--run-id",
        run_id,
        "--families",
        "classical",
        "--trials",
        "1",
        "--min-train",
        "40",
        "--horizon",
        "2",
        "--step",
        "14",
        "--metric",
        "mae",
        "--seed",
        "17",
        "--workers",
        "2",
        "--telemetry-interval",
        "0",
        "--m0-metodo",
        "mbb-directo",
        "--m0-n-series",
        "1",
        "--m0-minimo-filas",
        "0",
        "--m0-columna",
        "sku_id=Item_ID",
        "--m0-columna",
        "timestamp=Date",
        "--m0-columna",
        "demand_qty=Avg_Usage_Per_Day",
        "--m0-columna",
        "lead_time_days=Restock_Lead_Time",
    ]


def test_cli_run_graba_ajuste_evaluacion_en_corrida_json(tmp_path: Path) -> None:
    db = crear_base_plataforma(tmp_path / "pred.db")
    raiz = tmp_path / "data"
    run_id = "test-eval-settings"
    args = _args_run_base(raiz, db, run_id)

    codigo = cli.main(args)

    assert codigo in (0, 8)
    corrida_path = raiz / "runs" / run_id / "corrida.json"
    assert corrida_path.exists()
    corrida = json.loads(corrida_path.read_text(encoding="utf-8"))
    assert corrida["evaluation"] == {"aggregation": "media_recortada", "trim": 0.1}


def test_cli_run_reanudacion_tras_interrupcion_conserva_identidad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = crear_base_plataforma(tmp_path / "pred.db")
    raiz = tmp_path / "data"
    run_id = "test-resume-identity"
    args = _args_run_base(raiz, db, run_id)

    def interrumpir(*_a: object, **_kw: object) -> None:
        raise KeyboardInterrupt("interrupcion simulada en primera ejecucion")

    monkeypatch.setattr(cli, "_run_pipeline", interrumpir)
    with pytest.raises(KeyboardInterrupt):
        cli.main(args)

    run_dir = raiz / "runs" / run_id
    identidad_path = run_dir / "identidad.json"
    assert identidad_path.exists()
    identidad_previa = json.loads(identidad_path.read_text(encoding="utf-8"))
    assert "evaluation" not in identidad_previa["settings"]

    monkeypatch.undo()
    codigo = cli.main(args)

    assert codigo in (0, 8)
    identidad_reanudada = json.loads(identidad_path.read_text(encoding="utf-8"))
    assert identidad_reanudada == identidad_previa
    corrida = json.loads((run_dir / "corrida.json").read_text(encoding="utf-8"))
    assert corrida["evaluation"] == {"aggregation": "media_recortada", "trim": 0.1}


@pytest.mark.parametrize("momento", ["escribiendo_panel", "antes_de_bitacora"])
def test_cli_run_se_recupera_de_una_caida_en_la_fase_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, momento: str
) -> None:
    raiz = tmp_path / "data"
    args = _args_run_base(raiz, crear_base_plataforma(tmp_path / "pred.db"), "caida")
    panel = raiz / "raw" / "panel_sintetico_fase0.csv"

    def caer(*_a: object, **_kw: object) -> None:
        raise SystemExit(86)

    if momento == "antes_de_bitacora":
        monkeypatch.setattr(fase0, "persistir_bitacora", caer)
    else:

        def escribir_a_medias(_marco: object, destino: Path, **_kw: object) -> None:
            Path(destino).write_text("sku_id,timest")
            raise SystemExit(86)

        monkeypatch.setattr(pd.DataFrame, "to_csv", escribir_a_medias)
    with pytest.raises(SystemExit):
        cli.main(args)
    monkeypatch.undo()
    assert panel.exists() is (momento == "antes_de_bitacora")
    depositado = panel.read_bytes() if panel.exists() else None

    codigo = cli.main(args)

    assert codigo in (0, 8)
    corrida = json.loads((raiz / "runs/caida/corrida.json").read_text())
    assert corrida["summary"]["m3"]["estado"] == "PUBLICADA"
    m0 = corrida["inputs"]["m0"]
    assert m0["reused"] is (depositado is not None)
    assert Path(m0["run_log"]).is_file()
    assert depositado in (None, panel.read_bytes())
    assert panel.stat().st_mode & 0o222 == 0


def test_cli_run_no_adopta_un_panel_de_otra_configuracion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raiz = tmp_path / "data"
    args = _args_run_base(raiz, crear_base_plataforma(tmp_path / "pred.db"), "otra")

    def caer(*_a: object, **_kw: object) -> None:
        raise SystemExit(86)

    monkeypatch.setattr(fase0, "persistir_bitacora", caer)
    with pytest.raises(SystemExit):
        cli.main(args)
    monkeypatch.undo()
    panel = raiz / "raw" / "panel_sintetico_fase0.csv"
    antes = panel.read_bytes()

    assert cli.main([*args, "--m0-seed", "43"]) == 1

    assert "Politica WORM" in capsys.readouterr().err
    assert panel.read_bytes() == antes
    assert [p.name for p in panel.parent.iterdir()] == [panel.name]


def test_la_huella_del_codigo_no_depende_de_los_finales_de_linea(
    tmp_path: Path,
) -> None:
    # Un checkout en Windows con core.autocrlf reescribe los finales de linea sin
    # cambiar el codigo; si la huella cambiara, ninguna corrida previa se reanudaria.
    from pred_engine.run_artifacts import huella_codigo

    lf, crlf = tmp_path / "lf", tmp_path / "crlf"
    for raiz, salto in ((lf, "\n"), (crlf, "\r\n")):
        (raiz / "pkg").mkdir(parents=True)
        (raiz / "pkg" / "modulo.py").write_bytes(f"a = 1{salto}b = 2{salto}".encode())

    assert huella_codigo(lf) == huella_codigo(crlf)
    (lf / "pkg" / "modulo.py").write_bytes(b"a = 1\nb = 3\n")
    assert huella_codigo(lf) != huella_codigo(crlf)


def test_cli_run_falla_l2_graba_ajuste_evaluacion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = crear_base_plataforma(tmp_path / "pred.db")
    raiz = tmp_path / "data"
    run_id = "test-l2-failure"
    args = _args_run_base(raiz, db, run_id)

    def fallar_fit(*_a: object, **_kw: object) -> None:
        raise RuntimeError("fallo provocado en la seleccion de modelos L2")

    monkeypatch.setattr(Pipeline, "fit", fallar_fit)
    codigo = cli.main(args)

    assert codigo == 1
    corrida_path = raiz / "runs" / run_id / "corrida.json"
    assert corrida_path.exists()
    corrida = json.loads(corrida_path.read_text(encoding="utf-8"))
    assert corrida["evaluation"] == {"aggregation": "media_recortada", "trim": 0.1}
    assert corrida["summary"]["complete"] is False
    etapas = {s["id"]: s["state"] for s in corrida["summary"]["stages"]}
    assert etapas["L2"] == "failed"


def test_cli_run_configuracion_invalida_no_envenena_run_id(tmp_path: Path) -> None:
    db = crear_base_plataforma(tmp_path / "pred.db")
    raiz = tmp_path / "data"
    run_id = "test-no-poison"
    args = _args_run_base(raiz, db, run_id)

    args_invalido = list(args)
    args_invalido[args_invalido.index("--min-train") + 1] = "0"
    assert cli.main(args_invalido) == 1
    assert not (raiz / "runs" / run_id / "identidad.json").exists()

    assert cli.main(args) in (0, 8)
    assert (raiz / "runs" / run_id / "corrida.json").exists()


def test_cli_run_workers_invalido_no_persiste_identidad(tmp_path: Path) -> None:
    db = crear_base_plataforma(tmp_path / "pred.db")
    raiz = tmp_path / "data"
    run_id = "test-workers-invalid"
    args = _args_run_base(raiz, db, run_id)
    args[args.index("--workers") + 1] = "0"
    assert cli.main(args) == 1
    assert not (raiz / "runs" / run_id / "identidad.json").exists()


def test_cli_run_trials_invalido_no_envenena_run_id(tmp_path: Path) -> None:
    db = crear_base_plataforma(tmp_path / "pred.db")
    raiz = tmp_path / "data"
    run_id = "test-trials-invalid"
    args = _args_run_base(raiz, db, run_id)
    args_invalido = list(args)
    args_invalido[args_invalido.index("--trials") + 1] = "0"
    assert cli.main(args_invalido) == 1
    assert not (raiz / "runs" / run_id / "identidad.json").exists()

    assert cli.main(args) in (0, 8)
    assert (raiz / "runs" / run_id / "corrida.json").exists()


def _publicar_parquet_minimo(tmp_path: Path) -> Path:
    csv = tmp_path / "mini.csv"
    csv.write_text(
        "sku_id,timestamp,demand_qty,lead_time_days\n"
        + "".join(f"105,2024-10-{dia:02d},10,3\n" for dia in range(1, 11)),
        encoding="utf-8",
    )
    raiz = tmp_path / "data"
    assert cli.main(["classify", "--csv", str(csv), "--data-root", str(raiz)]) == 0
    return raiz / "processed" / "mini.parquet"


def test_cli_verify_parquet_sku_anidado_sale_6_sin_traza(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    publicado = _publicar_parquet_minimo(tmp_path)
    tabla = pq.read_table(publicado)
    anidado = tabla.set_column(
        tabla.schema.get_field_index("sku_id"),
        "sku_id",
        pa.array([["sku"]] * len(tabla)),
    )
    externo = tmp_path / "anidado.parquet"
    pq.write_table(
        anidado.replace_schema_metadata(
            {b"pred_engine": tabla.schema.metadata[b"pred_engine"]}
        ),
        externo,
    )
    capsys.readouterr()

    codigo = cli.main(["verify", "--parquet", str(externo)])

    assert codigo == 6
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err
    assert "sku_id debe ser String" in captured.err
    assert "contrato_1_4: accepted" not in captured.out


@pytest.mark.parametrize(
    ("campo", "valor"),
    [
        ("reserved_days", -2),
        ("reserved_days", 0),
        ("reserved_days", 2.5),
        ("reserved_days", True),
        ("t_star", "2024-01-01"),
        ("first_reserved", "2013-01-01"),
        ("last_observed", "2013-01-01"),
    ],
    ids=lambda v: str(v),
)
def test_cli_verify_parquet_metadatos_de_reserva_incoherentes_sale_6(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    campo: str,
    valor: object,
) -> None:
    publicado = _publicar_parquet_minimo(tmp_path)
    tabla = pq.read_table(publicado)
    metadatos = dict(tabla.schema.metadata)
    corte = json.loads(metadatos[b"pred_engine"])
    corte[campo] = valor
    metadatos[b"pred_engine"] = json.dumps(corte).encode("utf-8")
    externo = tmp_path / "incoherente.parquet"
    pq.write_table(tabla.replace_schema_metadata(metadatos), externo)
    capsys.readouterr()

    codigo = cli.main(["verify", "--parquet", str(externo)])

    assert codigo == 6
    captured = capsys.readouterr()
    assert "vuelva a importar desde el CSV" in captured.err
    assert "contrato_1_4: accepted" not in captured.out


def test_cli_run_parquet_con_reserva_negativa_falla_antes_de_crear_la_corrida(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    publicado = _publicar_parquet_minimo(tmp_path)
    tabla = pq.read_table(publicado)
    metadatos = dict(tabla.schema.metadata)
    corte = json.loads(metadatos[b"pred_engine"])
    corte["reserved_days"] = -2
    metadatos[b"pred_engine"] = json.dumps(corte).encode("utf-8")
    externo = tmp_path / "negativa.parquet"
    pq.write_table(tabla.replace_schema_metadata(metadatos), externo)
    db = crear_base_plataforma(tmp_path / "pred.db")
    raiz = tmp_path / "corridas"
    args = _args_run_base(raiz, db, "reserva-negativa")
    posicion = args.index("--seed-csv")
    args[posicion : posicion + 2] = ["--parquet", str(externo)]
    capsys.readouterr()

    codigo = cli.main(args)

    assert codigo != 0
    assert "Traceback" not in capsys.readouterr().err
    assert not (raiz / "runs" / "reserva-negativa").exists()


def test_cli_verify_no_parquet_retorna_6_sin_traza(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_parquet = tmp_path / "falso.parquet"
    fake_parquet.write_text("bytes no parquet\n", encoding="utf-8")
    codigo = cli.main(["verify", "--parquet", str(fake_parquet)])
    assert codigo == 6
    err = capsys.readouterr().err
    assert "el archivo no es un Parquet legible; vuelva a importar desde el CSV" in err


def test_cli_verify_fraccion_distinta_0_2_retorna_6(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parquet_path = tmp_path / "fraccion_invalida.parquet"
    df = pd.DataFrame(
        {
            "sku_id": ["105"],
            "timestamp": pd.to_datetime(["2024-10-01"]),
            "demand_qty": [10.0],
            "lead_time_days": [5],
            "sku_class": ["smooth"],
        }
    )
    meta = {
        "t_star": "2024-10-01",
        "first_reserved": "2024-10-01",
        "last_observed": "2024-10-01",
        "reserved_days": 1,
        "fraction": 0.3,
        "exclusions": [],
    }
    tabla = pa.Table.from_pandas(df)
    meta_schema = {
        **(tabla.schema.metadata or {}),
        b"pred_engine": json.dumps(meta).encode("utf-8"),
    }
    pq.write_table(tabla.replace_schema_metadata(meta_schema), parquet_path)

    codigo = cli.main(["verify", "--parquet", str(parquet_path)])
    assert codigo == 6
    err = capsys.readouterr().err
    assert "vuelva a importar desde el CSV" in err


def test_cli_classify_parquet_con_bandera_origen_falla(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parquet_path = tmp_path / "panel.parquet"
    df = pd.DataFrame(
        {
            "sku_id": ["105"],
            "timestamp": pd.to_datetime(["2024-10-01"]),
            "demand_qty": [10.0],
            "lead_time_days": [5],
            "sku_class": ["smooth"],
        }
    )
    meta = {
        "t_star": "2024-10-01",
        "first_reserved": "2024-10-01",
        "last_observed": "2024-10-01",
        "reserved_days": 1,
        "fraction": 0.2,
        "exclusions": [],
    }
    tabla = pa.Table.from_pandas(df)
    meta_schema = {
        **(tabla.schema.metadata or {}),
        b"pred_engine": json.dumps(meta).encode("utf-8"),
    }
    pq.write_table(tabla.replace_schema_metadata(meta_schema), parquet_path)

    for bandera in ("--datos-reales", "--datos-sinteticos"):
        codigo = cli.main(
            [
                "classify",
                "--parquet",
                str(parquet_path),
                bandera,
                "--data-root",
                str(tmp_path / "data"),
            ]
        )
        assert codigo == 1
        err = capsys.readouterr().err
        assert "error: --datos-sinteticos/--datos-reales solo aplican con --csv" in err
