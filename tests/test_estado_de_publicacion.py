"""El codigo de salida y los archivos coinciden con el estado durable de M3."""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from pred_engine.cli import main
from pred_engine.forecasting.control_reanudacion import controlador
from pred_engine.optimizacion.router import SelectionRouter
from tests._plataforma import crear_base_plataforma
from tests.test_progreso_corrida import _ARGS, _csv

_PARADA = json.dumps({"code": "platform.run_stopped", "detail": "parada del operador"})


class _Corrida:
    """Una corrida de dos SKU y dos familias que se puede repetir igual."""

    def __init__(
        self,
        raiz: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self.db = crear_base_plataforma(raiz / "data" / "pred.db")
        self.averiadas: set[tuple[str, str]] = set()
        self.stderr = ""
        self._capsys = capsys
        self._args = [
            "run", "--csv", str(_csv(raiz)), "--data-root", str(raiz / "data"),
            "--run-id", "corrida", *_ARGS, "--workers", "1",
        ]  # fmt: skip
        ajustar = SelectionRouter.execute_with_walk_forward

        def con_averia(router: SelectionRouter, request: Any, decision: Any) -> Any:
            if (request.sku_id, decision.family) in self.averiadas:
                raise RuntimeError("fallo transitorio de L2")
            return ajustar(router, request, decision)

        monkeypatch.setattr(SelectionRouter, "execute_with_walk_forward", con_averia)

    def correr(self, *extra: str) -> tuple[int, dict[str, Any]]:
        codigo = main([*self._args, *extra])
        salida = self._capsys.readouterr()
        self.stderr = salida.err
        return codigo, json.loads(salida.out.strip().splitlines()[-1])

    def sql(self, texto: str, *valores: object) -> list[tuple[Any, ...]]:
        with sqlite3.connect(self.db) as conn:
            return conn.execute(texto, valores).fetchall()

    def estado(self) -> str:
        return self.sql("SELECT estado FROM ejecuciones")[0][0]


@pytest.fixture
def corrida(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> _Corrida:
    return _Corrida(tmp_path, capsys, monkeypatch)


def _eventos(resumen: dict[str, Any]) -> list[dict[str, Any]]:
    ruta = Path(resumen["run_dir"]) / "progreso.jsonl"
    return [json.loads(linea) for linea in ruta.read_text().splitlines()]


def test_un_fallo_del_reintento_no_cambia_la_salida_de_una_publicacion_limpia(
    corrida: _Corrida,
) -> None:
    codigo, primera = corrida.correr()
    assert (codigo, corrida.estado()) == (0, "completada")

    shutil.rmtree(Path(primera["run_dir"]) / "checkpoints")
    corrida.averiadas = {("sku-b", "ml")}
    codigo, reintento = corrida.correr()

    assert reintento["m3"]["publicada_previamente"] is True
    assert [(f["sku_id"], f["family"]) for f in reintento["failures"]] == [
        ("sku-b", "ml")
    ]
    assert (codigo, corrida.estado()) == (0, "completada")
    assert _eventos(reintento)[-1]["exit_code"] == 0


@pytest.mark.parametrize("cae_antes_de_finalizar", [False, True])
def test_un_reintento_sano_conserva_la_salida_de_una_publicacion_con_fallos(
    corrida: _Corrida, cae_antes_de_finalizar: bool
) -> None:
    corrida.averiadas = {("sku-b", "ml")}
    codigo, primera = corrida.correr()
    assert (codigo, corrida.estado()) == (8, "completada_con_fallos")
    # El SKU averiado solo salio al cerrar L2: ningun veredicto ni conteo lo delata.
    assert primera["m3"]["n_fallos"] == 0
    if cae_antes_de_finalizar:
        # El proceso murio entre la publicacion de M3 y el cierre de la ejecucion.
        with sqlite3.connect(corrida.db) as conn:
            conn.execute(
                "UPDATE ejecuciones SET estado = 'ejecutando', finalizada_en = NULL"
            )

    corrida.averiadas = set()
    codigo, reintento = corrida.correr()

    assert reintento["m3"]["publicada_previamente"] is True
    assert reintento["failures"] == []
    assert (codigo, corrida.estado()) == (8, "completada_con_fallos")


def test_una_parada_del_operador_durante_l4_sale_con_1_y_lo_dice(
    corrida: _Corrida, monkeypatch: pytest.MonkeyPatch
) -> None:
    publicar = controlador.publicar

    def parar_y_publicar(*args: Any, **kwargs: Any) -> Any:
        with sqlite3.connect(corrida.db) as operador:
            operador.execute(
                "UPDATE ejecuciones SET estado = 'detenida', error_json = ?", (_PARADA,)
            )
        return publicar(*args, **kwargs)

    monkeypatch.setattr(controlador, "publicar", parar_y_publicar)
    codigo, resumen = corrida.correr()

    assert codigo == 1
    assert "el operador detuvo" in corrida.stderr
    assert resumen["m3"]["estado"] == "PUBLICADA"
    assert corrida.sql("SELECT estado, error_json FROM ejecuciones") == [
        ("detenida", _PARADA)
    ]
    assert _eventos(resumen)[-1]["exit_code"] == 1


@pytest.mark.parametrize("perdida", ["directorio", "un_csv"])
def test_repetir_una_publicacion_repone_los_archivos_que_faltan(
    corrida: _Corrida, perdida: str
) -> None:
    _, primera = corrida.correr()
    archivos = [
        Path(ruta)
        for grupo in ("archivos", "csv")
        for ruta in primera["m3"][grupo].values()
    ]
    originales = {ruta: ruta.read_bytes() for ruta in archivos}
    carpeta = archivos[0].parent
    borrado = carpeta / "m3_veredictos.csv"
    if perdida == "directorio":
        shutil.rmtree(carpeta.parent)
    else:
        borrado.unlink()
        (carpeta / "notas.txt").write_text("del usuario")
    marcas = {r: r.stat().st_mtime_ns for r in archivos if r.exists()}

    codigo, reintento = corrida.correr()

    assert codigo == 0
    assert reintento["m3"]["archivos"] == primera["m3"]["archivos"]
    assert {ruta: ruta.read_bytes() for ruta in archivos} == originales
    # Lo que seguia en disco no se reescribe ni se borra.
    assert {r: r.stat().st_mtime_ns for r in marcas} == marcas
    if perdida == "un_csv":
        assert (carpeta / "notas.txt").read_text() == "del usuario"
    assert not list(carpeta.parent.glob(".*"))


def test_si_l2_excluye_todo_el_resumen_nombra_cada_exclusion(
    corrida: _Corrida,
) -> None:
    codigo, resumen = corrida.correr("--min-train", "95")

    assert codigo == 1
    assert resumen["failed_stage"] == "L2"
    anotadas = [
        {k: v for k, v in e.items() if k in ("sku_id", "cause", "code", "facts")}
        for e in _eventos(resumen)
        if e["event"] == "excluded"
    ]
    assert [e["sku_id"] for e in anotadas] == ["sku-a", "sku-b"]
    assert resumen["exclusions"] == anotadas
    assert resumen["excluded_count"] == 2
    carpeta = Path(resumen["run_dir"])
    guardado = json.loads((carpeta / "corrida.json").read_text())["summary"]
    assert guardado["exclusions"] == anotadas
    topologia = json.loads((carpeta / "topologia.json").read_text())
    assert topologia["excluded_count"] == 2
