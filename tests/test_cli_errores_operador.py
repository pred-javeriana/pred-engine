"""CLI: los errores del operador salen con su codigo y una sola linea, sin traza."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from pred_engine import cli
from pred_engine.aumentacion import fase0
from tests._plataforma import crear_base_plataforma

_CABECERA = "sku_id,timestamp,demand_qty,lead_time_days\n"
_FILAS = "".join(f"A,2024-10-{dia:02d},10,3\n" for dia in range(1, 11))


def _csv(tmp_path: Path, filas: str = _FILAS, encoding: str = "utf-8") -> Path:
    ruta = tmp_path / "ventas.csv"
    ruta.write_text(_CABECERA + filas, encoding=encoding)
    return ruta


def _publicado(tmp_path: Path) -> Path:
    raiz = tmp_path / "origen"
    csv = _csv(tmp_path)
    assert cli.main(["classify", "--csv", str(csv), "--data-root", str(raiz)]) == 0
    return raiz / "processed" / "ventas.parquet"


def _con_metadatos(parquet: Path, contenido: bytes) -> Path:
    tabla = pq.read_table(parquet)
    destino = parquet.with_name("alterado.parquet")
    metadatos = {**tabla.schema.metadata, b"pred_engine": contenido}
    pq.write_table(tabla.replace_schema_metadata(metadatos), destino)
    return destino


def _run_parquet(tmp_path: Path, parquet: Path, *extra: str) -> list[str]:
    db = tmp_path / "pred.db"
    if not db.exists():
        crear_base_plataforma(db)
    return [
        "run",
        "--parquet",
        str(parquet),
        "--data-root",
        str(tmp_path / "corridas"),
        "--db-path",
        str(db),
        "--families",
        "classical",
        *extra,
    ]


def _unica_linea(capsys: pytest.CaptureFixture[str]) -> str:
    consola = capsys.readouterr()
    assert "Traceback" not in consola.out + consola.err
    lineas = consola.err.splitlines()
    assert len(lineas) == 1, consola.err
    return lineas[0]


@pytest.fixture
def ilegible(tmp_path: Path) -> Path:
    parquet = _publicado(tmp_path)
    parquet.chmod(0)
    if os.access(parquet, os.R_OK):
        pytest.skip("este usuario ignora los permisos de lectura")
    return parquet


def test_ayuda_de_classify_describe_el_parquet_que_acepta(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for argumentos in (["--help"], ["classify", "--help"]):
        with pytest.raises(SystemExit) as salida:
            cli.main(argumentos)
        assert salida.value.code == 0
        ayuda = " ".join(capsys.readouterr().out.split())
        assert "Parquet 1.4 publicado por pred-engine" in ayuda
        assert "1.2" not in ayuda


def test_verify_sin_permiso_de_lectura_sale_1(
    ilegible: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    assert cli.main(["verify", "--parquet", str(ilegible)]) == 1
    assert "Permission denied" in _unica_linea(capsys)


def test_run_sin_permiso_de_lectura_nombra_el_permiso(
    ilegible: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    assert cli.main(_run_parquet(tmp_path, ilegible)) == 1
    error = _unica_linea(capsys)
    assert "Permission denied" in error
    assert "metadatos" not in error


@pytest.mark.parametrize("truncar", [False, True], ids=["texto", "truncado"])
def test_run_con_contenido_no_parquet_no_culpa_a_los_metadatos(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], truncar: bool
) -> None:
    falso = tmp_path / "falso.parquet"
    datos = _publicado(tmp_path).read_bytes()
    falso.write_bytes(datos[: len(datos) // 2] if truncar else b"no es parquet\n")
    capsys.readouterr()
    assert cli.main(_run_parquet(tmp_path, falso)) == 1
    assert "el archivo no es un Parquet legible" in _unica_linea(capsys)


@pytest.mark.parametrize("comando", ["probe", "ingest"])
def test_raiz_de_datos_que_es_un_archivo_sale_1_y_no_lo_toca(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], comando: str
) -> None:
    raiz = tmp_path / "raiz"
    raiz.write_bytes(b"contenido del operador\n")
    argumentos = [comando, "--csv", str(_csv(tmp_path)), "--data-root", str(raiz)]
    assert cli.main([*argumentos, "--api-key", "clave-de-prueba"]) == 1
    assert "Not a directory" in _unica_linea(capsys)
    assert raiz.read_bytes() == b"contenido del operador\n"


@pytest.mark.parametrize(
    ("entrada", "objetivo", "argumentos"),
    [
        (cli.main, "pred_engine.cli._cmd_verify", ["verify", "--parquet", "x"]),
        (
            fase0.main,
            "pred_engine.aumentacion.fase0.ejecutar_fase_0",
            ["semilla.csv"],
        ),
    ],
    ids=["pred-engine", "pred-engine-fase0"],
)
def test_ctrl_c_sale_130_con_una_linea(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    entrada: Callable[[list[str]], int],
    objetivo: str,
    argumentos: list[str],
) -> None:
    def interrumpir(*_a: object, **_k: object) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(objetivo, interrumpir)
    assert entrada(argumentos) == 130
    assert _unica_linea(capsys) == "interrumpido por el operador (Ctrl-C)"


@pytest.mark.parametrize(
    ("cambio", "causa"),
    [
        ({"fraction": 0.5}, "fraction debe ser 0.2; recibido 0.5"),
        ({"fraction": None}, "fraction debe ser numerica"),
        ({"t_star": ...}, "falta el campo 't_star'"),
    ],
    ids=["fraccion", "nula", "campo-ausente"],
)
@pytest.mark.parametrize("comando", ["verify", "run"])
def test_metadatos_presentes_pero_invalidos_nombran_la_causa(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    comando: str,
    cambio: dict[str, object],
    causa: str,
) -> None:
    parquet = _publicado(tmp_path)
    corte = json.loads(pq.read_schema(parquet).metadata[b"pred_engine"]) | cambio
    corte = {clave: valor for clave, valor in corte.items() if valor is not ...}
    alterado = _con_metadatos(parquet, json.dumps(corte).encode())
    capsys.readouterr()
    if comando == "verify":
        assert cli.main(["verify", "--parquet", str(alterado)]) == 6
    else:
        assert cli.main(_run_parquet(tmp_path, alterado)) == 1
    error = _unica_linea(capsys)
    assert causa in error
    assert "no contiene los metadatos" not in error
    assert "vuelva a importar desde el CSV" in error


@pytest.mark.parametrize("valor", ["entorno", ""], ids=["definida", "vacia"])
def test_classify_usa_pred_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, valor: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRED_DATA_ROOT", valor)
    assert cli.main(["classify", "--csv", str(_csv(tmp_path))]) == 0
    esperada = tmp_path / (valor or "data") / "processed" / "ventas.parquet"
    assert list(tmp_path.rglob("*.parquet")) == [esperada]


@pytest.mark.parametrize("comando", ["probe", "ingest"])
def test_probe_e_ingest_usan_pred_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, comando: str
) -> None:
    class Proveedor:
        def complete(self, prompt: str, *, temperature: float, timeout: float) -> str:
            return json.dumps(
                {
                    "status": "accepted",
                    "diagnostic": [
                        {
                            "field": "schema",
                            "severity": "info",
                            "message": "ok",
                            "action": None,
                        }
                    ],
                }
            )

    monkeypatch.setattr(cli, "build_llm_provider", lambda *_a, **_k: Proveedor())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRED_DATA_ROOT", "entorno")
    argumentos = [comando, "--csv", str(_csv(tmp_path)), "--api-key", "clave"]
    assert cli.main(argumentos) == 0
    assert (tmp_path / "entorno" / "raw" / "ventas.csv").is_file()
    assert not (tmp_path / "data").exists()


def test_run_parquet_no_exige_clave_del_proveedor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for variable in ("PRED_LLM_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(variable, raising=False)
    parquet = _publicado(tmp_path)
    solicitudes = []

    def ejecutar(_pipeline: object, solicitud: object) -> None:
        solicitudes.append(solicitud)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_run_pipeline", ejecutar)
    capsys.readouterr()
    codigo = cli.main(_run_parquet(tmp_path, parquet, "--provider", "gemini"))
    assert codigo == 130, capsys.readouterr().err
    assert [s.provider for s in solicitudes] == [None]

    # Con CSV la sonda si se usa y la clave sigue siendo obligatoria.
    argumentos = _run_parquet(tmp_path, _csv(tmp_path), "--provider", "gemini")
    argumentos[argumentos.index("--parquet")] = "--csv"
    capsys.readouterr()
    assert cli.main(argumentos) == 1
    assert "Falta API key" in _unica_linea(capsys)
    assert len(solicitudes) == 1


@pytest.mark.parametrize(
    ("fila", "mensaje"),
    [
        (" ,2024-10-02,1,3\n", "sku_id vacio en fila 1"),
        ("A,2024-10-02,nan,3\n", "violacion Pydantic en fila 1: demand_qty: "),
    ],
    ids=["sku-en-blanco", "demanda-nan"],
)
def test_fila_invalida_sale_3_sin_volcado_de_pydantic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], fila: str, mensaje: str
) -> None:
    csv = _csv(tmp_path, "A,2024-10-01,1,3\n" + fila)
    raiz = tmp_path / "data"
    assert cli.main(["classify", "--csv", str(csv), "--data-root", str(raiz)]) == 3
    error = _unica_linea(capsys)
    assert mensaje in error
    assert "errors.pydantic.dev" not in error


def test_probe_no_deposita_un_csv_que_no_es_utf8(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = _csv(tmp_path, "Año,2024-10-01,1,3\n", encoding="latin-1")
    raiz = tmp_path / "data"
    argumentos = ["--csv", str(csv), "--data-root", str(raiz), "--api-key", "clave"]
    assert cli.main(["probe", *argumentos]) == 1
    assert "no esta codificado en UTF-8" in _unica_linea(capsys)
    assert not list(raiz.rglob("*.csv"))

    # ingest si conserva el deposito junto a su informe, pero tampoco vuelca la traza.
    assert cli.main(["ingest", *argumentos]) == 1
    assert "no esta codificado en UTF-8" in _unica_linea(capsys)
