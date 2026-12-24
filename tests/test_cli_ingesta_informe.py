"""CLI de ingesta: informe en archivo y conflicto de nombre en raw/ (G1, G5)."""

from __future__ import annotations

import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from pred_engine import cli


def _csv(ruta: Path, salto: int = 0) -> Path:
    inicio = date(2026, 1, 1)
    filas = ["sku_id,timestamp,demand_qty,lead_time_days"]
    for i in range(60):
        dia = (inicio + timedelta(days=i)).isoformat()
        filas.append(f"FIL-0001,{dia},{5 + i % 7 + salto},7")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text("\n".join(filas) + "\n", encoding="utf-8")
    return ruta


def _sha(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def test_classify_deja_el_informe_y_lo_imprime(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = _csv(tmp_path / "e" / "ventas.csv")
    raiz = tmp_path / "data"

    codigo = cli.main(["classify", "--csv", str(csv), "--data-root", str(raiz)])

    informe = raiz / "ingestas" / f"{_sha(csv)}.json"
    assert codigo == 0
    assert f"informe: {informe}" in capsys.readouterr().out
    assert json.loads(informe.read_text(encoding="utf-8"))["status"] == "accepted"


def test_classify_sale_con_7_ante_un_conflicto_y_no_pisa_nada(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raiz = tmp_path / "data"
    primero = _csv(tmp_path / "a" / "ventas.csv")
    assert cli.main(["classify", "--csv", str(primero), "--data-root", str(raiz)]) == 0
    guardado = (raiz / "raw" / "ventas.csv").read_bytes()
    nuevo = _csv(tmp_path / "b" / "ventas.csv", salto=3)
    capsys.readouterr()

    codigo = cli.main(["classify", "--csv", str(nuevo), "--data-root", str(raiz)])

    assert codigo == 7
    assert "confirme para conservar ambos" in capsys.readouterr().err
    assert (raiz / "raw" / "ventas.csv").read_bytes() == guardado
    informe = json.loads(
        (raiz / "ingestas" / f"{_sha(nuevo)}.json").read_text(encoding="utf-8")
    )
    assert informe["status"] == "needs_confirmation"


def test_classify_con_confirmacion_conserva_ambos(tmp_path: Path) -> None:
    raiz = tmp_path / "data"
    primero = _csv(tmp_path / "a" / "ventas.csv")
    assert cli.main(["classify", "--csv", str(primero), "--data-root", str(raiz)]) == 0
    nuevo = _csv(tmp_path / "b" / "ventas.csv", salto=3)

    codigo = cli.main(
        [
            "classify",
            "--csv",
            str(nuevo),
            "--data-root",
            str(raiz),
            "--confirm-overwrite",
        ]
    )

    assert codigo == 0
    assert len(list((raiz / "raw").iterdir())) == 2
    informe = json.loads(
        (raiz / "ingestas" / f"{_sha(nuevo)}.json").read_text(encoding="utf-8")
    )
    assert informe["status"] == "accepted"
    assert informe["deposit"]["would_overwrite"] is True


@pytest.mark.parametrize(
    ("timestamp", "lead"),
    [
        pytest.param("2026-01-01T00:00:00Z", "7", id="timestamp-z"),
        pytest.param("1500-01-01", "7", id="timestamp-1500"),
        pytest.param("9999-12-31", "7", id="timestamp-9999"),
        pytest.param("2026-01-01", "1e20", id="lead-1e20"),
    ],
)
def test_classify_conversion_fuera_del_contrato_sale_con_3(
    tmp_path: Path, timestamp: str, lead: str
) -> None:
    csv = _csv(tmp_path / "e" / "ventas.csv")
    with csv.open("a", encoding="utf-8") as archivo:
        archivo.write(f"FIL-0002,{timestamp},5,{lead}\n")
    raiz = tmp_path / "data"

    codigo = cli.main(["classify", "--csv", str(csv), "--data-root", str(raiz)])

    assert codigo == 3
    informe = json.loads(
        (raiz / "ingestas" / f"{_sha(csv)}.json").read_text(encoding="utf-8")
    )
    assert informe["status"] == "failed"
    assert informe["error"]["code"] == "ingest.schema_barrier"
    assert not (raiz / "processed" / "ventas.parquet").exists()


def test_classify_con_una_fila_invalida_sale_con_3_y_deja_el_informe_fallido(
    tmp_path: Path,
) -> None:
    csv = _csv(tmp_path / "e" / "ventas.csv")
    with csv.open("a", encoding="utf-8") as archivo:
        archivo.write("FIL-0002,2026-01-01,5,abc\n")
    raiz = tmp_path / "data"

    codigo = cli.main(["classify", "--csv", str(csv), "--data-root", str(raiz)])

    assert codigo == 3
    informe = json.loads(
        (raiz / "ingestas" / f"{_sha(csv)}.json").read_text(encoding="utf-8")
    )
    assert informe["status"] == "failed"
    assert informe["error"]["code"] == "ingest.schema_barrier"


def _informe(raiz: Path, csv: Path) -> dict[str, object]:
    return json.loads(
        (raiz / "ingestas" / f"{_sha(csv)}.json").read_text(encoding="utf-8")
    )


@pytest.mark.parametrize(
    "cabecera",
    [
        pytest.param("producto,fecha,cantidad,tiempo_reposicion", id="renombradas"),
        pytest.param("sku_id,timestamp,demand_qty", id="sin-lead-time"),
        pytest.param("sku_id;timestamp;demand_qty;lead_time_days", id="separador"),
    ],
)
def test_classify_con_columnas_faltantes_publica_header_rejected(
    tmp_path: Path, cabecera: str
) -> None:
    csv = tmp_path / "e" / "ventas.csv"
    csv.parent.mkdir()
    csv.write_text(f"{cabecera}\nFIL-0001,2026-01-01,5,7\n", encoding="utf-8")
    raiz = tmp_path / "data"

    codigo = cli.main(["classify", "--csv", str(csv), "--data-root", str(raiz)])

    informe = _informe(raiz, csv)
    assert codigo == 2
    assert informe["status"] == "rejected"
    error = informe["error"]
    assert isinstance(error, dict)
    assert error["code"] == "ingest.header_rejected"
    assert error["retryable"] is False
    assert "faltan columnas canonicas" in error["detail"]
    assert not (raiz / "processed" / "ventas.parquet").exists()


@pytest.mark.parametrize(
    ("contenido", "texto"),
    [
        pytest.param(
            "sku_id,timestamp,demand_qty,lead_time_days\nCAFÉ-1,2026-01-01,3,7\n".encode(
                "cp1252"
            ),
            "UTF-8",
            id="windows-1252",
        ),
        pytest.param(
            b"sku_id,timestamp,demand_qty,lead_time_days\nA,2026-01-01,3,7,9\n"
            b"B,2026-01-01\nC,2026-01-02,1,1,1,1\n",
            "CSV",
            id="no-es-csv",
        ),
    ],
)
def test_classify_de_un_archivo_ilegible_sale_con_3_y_no_es_reintentable(
    tmp_path: Path, contenido: bytes, texto: str
) -> None:
    csv = tmp_path / "e" / "ventas.csv"
    csv.parent.mkdir()
    csv.write_bytes(contenido)
    raiz = tmp_path / "data"

    codigo = cli.main(["classify", "--csv", str(csv), "--data-root", str(raiz)])

    informe = _informe(raiz, csv)
    assert codigo == 3
    assert informe["status"] == "failed"
    error = informe["error"]
    assert isinstance(error, dict)
    assert error["code"] == "ingest.schema_barrier"
    assert error["retryable"] is False
    assert texto in error["detail"]
    assert not (raiz / "processed" / "ventas.parquet").exists()


def test_classify_rechaza_filas_con_fecha_posterior_a_la_ingesta(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = _csv(tmp_path / "e" / "ventas.csv")
    with csv.open("a", encoding="utf-8") as archivo:
        archivo.write("FIL-0002,2099-01-01,5,7\nFIL-0003,2098-06-30,5,7\n")
    raiz = tmp_path / "data"

    codigo = cli.main(["classify", "--csv", str(csv), "--data-root", str(raiz)])

    informe = _informe(raiz, csv)
    assert codigo == 3
    assert informe["status"] == "failed"
    error = informe["error"]
    assert isinstance(error, dict)
    assert error["code"] == "ingest.schema_barrier"
    assert "2 filas" in error["detail"]
    assert "2099-01-01" in error["detail"]
    assert error["column"] == "timestamp"
    assert not (raiz / "processed" / "ventas.parquet").exists()


def _clasificar(raiz: Path, opcion: str, ruta: Path, *extra: str) -> int:
    return cli.main(["classify", opcion, str(ruta), "--data-root", str(raiz), *extra])


def test_classify_parquet_no_reemplaza_otro_panel_del_mismo_nombre(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raiz, otra = tmp_path / "data", tmp_path / "otra"
    assert _clasificar(raiz, "--csv", _csv(tmp_path / "a" / "ventas.csv")) == 0
    ajeno = _csv(tmp_path / "b" / "ventas.csv", salto=3)
    assert _clasificar(otra, "--csv", ajeno) == 0
    publicado = raiz / "processed" / "ventas.parquet"
    entrante = otra / "processed" / "ventas.parquet"
    antes, nuevo = publicado.read_bytes(), entrante.read_bytes()
    assert antes != nuevo
    capsys.readouterr()

    assert _clasificar(raiz, "--parquet", entrante) == 7

    error = capsys.readouterr().err
    assert "processed/ventas.parquet ya existe con otro contenido" in error
    assert "informe:" not in error
    assert publicado.read_bytes() == antes
    assert [p.name for p in publicado.parent.iterdir()] == ["ventas.parquet"]

    # Confirmar conserva ambos y repetirlo no crea una tercera copia.
    for _ in range(2):
        assert _clasificar(raiz, "--parquet", entrante, "--confirm-overwrite") == 0
        copia = raiz / "processed" / f"ventas-{_sha(entrante)[:8]}.parquet"
        assert str(copia) in capsys.readouterr().out
        assert publicado.read_bytes() == antes
        assert copia.read_bytes() == nuevo
        assert len(list(publicado.parent.iterdir())) == 2


def test_classify_parquet_se_puede_repetir_con_el_mismo_panel(tmp_path: Path) -> None:
    raiz, otra = tmp_path / "data", tmp_path / "otra"
    assert _clasificar(otra, "--csv", _csv(tmp_path / "ventas.csv")) == 0
    entrante = otra / "processed" / "ventas.parquet"

    # Primera vez, repeticion identica y el propio archivo publicado.
    assert _clasificar(raiz, "--parquet", entrante) == 0
    assert _clasificar(raiz, "--parquet", entrante) == 0
    assert _clasificar(raiz, "--parquet", raiz / "processed" / "ventas.parquet") == 0
    assert (raiz / "processed" / "ventas.parquet").read_bytes() == entrante.read_bytes()


def test_classify_csv_no_reemplaza_un_panel_publicado_desde_parquet(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raiz, otra = tmp_path / "data", tmp_path / "otra"
    assert _clasificar(otra, "--csv", _csv(tmp_path / "a" / "ventas.csv")) == 0
    assert _clasificar(raiz, "--parquet", otra / "processed" / "ventas.parquet") == 0
    publicado = raiz / "processed" / "ventas.parquet"
    antes = publicado.read_bytes()
    nuevo = _csv(tmp_path / "b" / "ventas.csv", salto=3)
    capsys.readouterr()

    assert _clasificar(raiz, "--csv", nuevo) == 7

    assert "processed/ventas.parquet ya existe" in capsys.readouterr().err
    assert publicado.read_bytes() == antes
    assert _informe(raiz, nuevo)["status"] == "needs_confirmation"

    assert _clasificar(raiz, "--csv", nuevo, "--confirm-overwrite") == 0
    assert publicado.read_bytes() == antes
    informe = _informe(raiz, nuevo)
    assert informe["status"] == "accepted"
    ruta = raiz / informe["published"]["parquet_path"]  # type: ignore[index]
    assert ruta != publicado and ruta.is_file()


def test_classify_csv_repone_su_propio_panel_alterado(tmp_path: Path) -> None:
    raiz = tmp_path / "data"
    csv = _csv(tmp_path / "ventas.csv")
    assert _clasificar(raiz, "--csv", csv) == 0
    publicado = raiz / "processed" / "ventas.parquet"
    antes = publicado.read_bytes()
    publicado.write_bytes(b"alterado")

    assert _clasificar(raiz, "--csv", csv) == 0

    assert publicado.read_bytes() == antes


@pytest.mark.parametrize("contenido", ["{roto", '{"schema": "otro"}', "otra_identidad"])
def test_classify_ignora_con_aviso_un_informe_ajeno_danado(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, contenido: str
) -> None:
    raiz = tmp_path / "data"
    ajeno = _csv(tmp_path / "a" / "ajeno.csv", salto=3)
    assert _clasificar(raiz, "--csv", ajeno) == 0
    danado = raiz / "ingestas" / f"{_sha(ajeno)}.json"
    if contenido == "otra_identidad":
        contenido = danado.read_text().replace(_sha(ajeno), "0" * 64)
    danado.write_text(contenido)
    nuevo = _csv(tmp_path / "b" / "ventas.csv")

    assert _clasificar(raiz, "--csv", nuevo) == 0

    assert _informe(raiz, nuevo)["status"] == "accepted"
    assert danado.read_text() == contenido
    avisos = [r for r in caplog.records if danado.name in r.getMessage()]
    assert avisos and {r.levelname for r in avisos} == {"WARNING"}


def test_classify_rechaza_su_propio_informe_danado(tmp_path: Path) -> None:
    raiz = tmp_path / "data"
    csv = _csv(tmp_path / "ventas.csv")
    assert _clasificar(raiz, "--csv", csv) == 0
    propio = raiz / "ingestas" / f"{_sha(csv)}.json"
    propio.write_text("{roto")

    assert _clasificar(raiz, "--csv", csv) == 1
    assert propio.read_text() == "{roto"
