# Módulo 3: evaluación retrospectiva y selección definitiva

M3 recibe el Parquet inmutable de M1 y los candidatos completos de M2. Pronostica
todas las ventanas completas de la reserva final del 20 % y la divide en un
bloque de selección y un bloque de prueba (ADR-023). En el bloque de selección
elige la familia campeona de cada categoría y la congela. En el bloque de
prueba emite los veredictos, prueba a cada campeón contra Seasonal Naive y
confirma al campeón de la categoría frente a las demás familias. Publica los
resultados de cada SKU entregado en el handoff y de cada SKU cuyos ajustes L2
fallaron todos. Estos últimos reciben FALLO_TECNICO con la causa registrada
por L2 y cuentan en los conteos y porcentajes de su clase. Sus unidades de
línea base se incluyen en el total previsto. Los SKU que M2 excluyó, antes de
L2 o por la regla de dos familias al cerrar L2, no reciben veredicto: la
publicación los lista en `m3_exclusiones` con su categoría, código y causa.
M3 no ejecuta HPO, no retunea y no desarrolla la interfaz de M4.

## Ejecución

La base central debe existir. La plataforma la crea mediante su migrador:

```bash
python -m pred_platform.dal.migrate --db data/pred.db
pred-engine run --csv ventas.csv --data-root data --db-path data/pred.db \
  --families classical ml --horizon 7 --step 28 --workers 4
```

El motor aplica automáticamente las migraciones M3 pendientes. Una base
inexistente produce un error claro antes de ejecutar M0 o M2. No crea otra
base. `--db-path` tiene prioridad sobre `PRED_DB_PATH`; sin ambos se usa
`{data-root}/pred.db`. La plataforma pasa su ruta efectiva al proceso del motor
y declara reales los datos de todo lanzamiento (`--datos-reales`).

Para datos aumentados o sintéticos se debe indicar `--datos-sinteticos`.
`--seed-csv` activa esa condición automáticamente. El protocolo conserva el
origen de los datos y rechaza cambiarlo para una misma ingesta. M1 publica
`source_file.datos_sinteticos` y `published.sha256`; la importación conserva
esa procedencia para el proceso que consume el Parquet. Un Parquet externo
sin procedencia mantiene origen desconocido. Las opciones `--datos-sinteticos`
y `--datos-reales` declaran explícitamente su origen; nunca se presume
real por omisión. El origen desconocido produce resultados exploratorios sin
valores p; no habilita VALIDADO. Se reutiliza una declaración anterior por
huella CSV o Parquet y un conflicto se rechaza antes de M1/HPO.
`ControladorEvaluacion` aplica la misma regla en la biblioteca: resuelve el
origen registrado en la base o en el informe M1, el origen declarado en
`PipelineInput` y la declaración del validador, y rechaza un conflicto antes
de registrar la ejecución. Una ruta Parquet registrada cuyo contenido cambió
ya no identifica su ingesta: se rechaza en lugar de heredar su procedencia.
La ejecución central guarda los ajustes efectivos de M2 que `build_pipeline`
usó (familias, ensayos, semilla); un `Pipeline` compuesto a mano los declara
con `m2_settings`. Un `run_id` de M2 ya registrado en la base solo se
reutiliza con los mismos ajustes que cambian resultados (familias, ensayos,
`min_train`, horizonte, paso, estacionalidad, métrica, semilla, y la versión
de código cuando ambas partes la registran); `workers` puede cambiar.
El origen declarado se asocia también a la huella de los bytes Parquet: otra
ingesta que publica los mismos bytes no puede declarar el origen contrario, y
una ruta registrada sin ninguna huella conocida no aporta procedencia.
Varios informes M1 aceptados de los mismos bytes no bloquean `run --parquet`:
el motor combina sus declaraciones y solo rechaza orígenes contrarios
(`provenance.origin_conflict`). Para identificar la fuente, prefiere el único
informe cuya ruta publicada coincide con la entrada. Si no hay coincidencia,
usa la única fuente aceptada o la única que declaró su origen; si quedan varias
fuentes, usa la huella Parquet.
Dos declaraciones nulas conservan el origen desconocido, nunca declaran datos
reales. M3 registra la huella de los bytes que L1 leyó, no la del archivo al llegar a
L4; un `IngestionArtifact` construido a mano sin `parquet_sha256` se rechaza
(use `Pipeline.ingest` o `ingestion_artifact_from_publication` sobre
`read_classified_publication`, que toman filas, huella, corte y exclusiones
de una sola lectura). El protocolo congelado guarda la configuración M2 efectiva, incluida la
versión de código del validador (`code`); una
`configuracion_m2` del llamador que la contradiga se rechaza antes de
registrar la ejecución.

- Salida 0: etapas completas y evidencia PUBLICADA.
- Salida 8: publicación completa con fallos técnicos aislados en M2 o M3.
- Salida 1: entrada, identidad, base o etapa inválida, o ejecución detenida por
  el operador.
- La salida sigue el estado durable de la ejecución
  (`m3.estado_ejecucion`): `completada`, `completada_con_fallos` o `detenida`.
- Un pipeline de biblioteca sin validador configurado puede conservar L4
  bloqueada. No representa una evaluación realizada.

Un solo veredicto resuelve el origen: `origen_ingesta`
(`pred_engine.comun.procedencia`). Une las declaraciones de `m3_ingestas` y
`m3_corridas` con `origen_declarado=1`, el informe M1 de la ingesta, los
informes aceptados que publicaron los mismos bytes Parquet y el
`datos_sinteticos` de la configuración de cada ejecución de esas ingestas.
Una ingesta sin declaración hereda el origen de otra que publicó los mismos
bytes. `ingest` y `classify` rechazan una declaración contraria a la de otro
informe aceptado de esos bytes: el informe queda `rejected` con el código
`provenance.origin_conflict`. Un informe dañado de otra ingesta se omite con un
aviso en el log; se rechaza el informe dañado de la propia ingesta, el de una
ingesta que la base asocia a los mismos bytes y, en `run --parquet`, cualquiera
cuando ningún informe legible reconoce el Parquet. `run` y `ControladorEvaluacion` usan el mismo
veredicto. La plataforma lo consulta antes de encolar una corrida:

```bash
pred-engine origen --ingest-id <sha> [--datos-sinteticos|--datos-reales] \
  [--data-root data] [--db-path data/pred.db]
```

El comando abre la base en modo de solo lectura, no aplica migraciones y no
escribe nada. Imprime una línea JSON `{"ingest_id", "datos_sinteticos"}` con
`true`, `false` o `null` y sale con 0. Un conflicto imprime
`{"code": "provenance.origin_conflict", "detail"}` y sale con 3; otro error
sale con 1. En frío tarda alrededor de 1 s, sobre todo por las importaciones
del CLI.

Los días reservados sin observación producen exclusiones de datos, no fallos
técnicos. Se omiten los orígenes sin contexto y se identifican las ventanas
sin objetivos completos. No se imputan ceros ni se acorta H. La ejecución de
plataforma solo termina después del resultado L4 y conserva su error si falla.

## Contrato de biblioteca

```python
from pred_engine.forecasting.control_reanudacion import ControladorEvaluacion
from pred_engine.forecasting.persistencia_evidencia import abrir_base_plataforma
from pred_engine.pipeline import EvaluationSettings, PipelineInput
from pred_engine.pipeline_setup import build_pipeline

with abrir_base_plataforma("data/pred.db") as conn:
    validator = ControladorEvaluacion(
        conn, "data/runs/mi-corrida",
        run_id_m2="mi-corrida", codigo_version="revision-del-codigo",
        datos_sinteticos=False, data_root="data",
    )
    pipeline = build_pipeline(
        EvaluationSettings(min_train=60, horizon=7, step=28),
        families=("classical", "ml"), validator=validator,
    )
    result = pipeline.run(PipelineInput(csv_path="ventas.csv", data_root="data", datos_sinteticos=False))
```

La conexión pertenece al llamador. La configuración y el identificador de la
corrida deben ser estables al reanudar. El CLI construye esa identidad desde
la entrada, las opciones y la versión de código. Guarda `identidad.json`
antes del HPO, por separado del resumen de cada intento. Rechazar otra entrada
no sustituye esa identidad ni bloquea la reanudación correcta. Si una corrida
antigua perdió tanto la identidad como un resumen completo, se exige restaurar
esa identidad o usar otra corrida; los checkpoints parciales no prueban por sí
solos cuál era el archivo de entrada original. SQLite conserva
el manifiesto autorizado y se consulta antes de restaurar un archivo perdido.

## Capacidades y propietarios

| Sección | Capacidad | Código | Pruebas |
| --- | --- | --- | --- |
| 3.0 | Identidad, fases y recuperación durable | `forecasting/control_reanudacion/`, `persistencia_evidencia/recuperacion.py` | `tests/forecasting/test_control_evaluacion.py`, pruebas de persistencia |
| 3.1 | Reserva fija, exclusiones y causalidad | `comun/reserva.py`, `generador_pronosticos/particion.py` | `tests/test_pipeline.py`, `test_generacion_reserva.py` |
| 3.2 | Manifiesto estricto y fábricas compartidas | `forecasting/adaptador_candidatos/` | `tests/forecasting/adaptador_candidatos/` |
| 3.3 | Ajuste único y ventanas diarias completas | `forecasting/generador_pronosticos/` | `tests/forecasting/test_generacion_reserva.py` |
| 3.4 | Métricas, bloques de la reserva, selección congelada, cinco veredictos, HLN-DM/BH por categoría y confirmación del campeón | `forecasting/evaluaciones/` | `tests/forecasting/evaluaciones/` |
| 3.5 | SQLite, Parquet/CSV y cartera precalculada | `forecasting/persistencia_evidencia/` | `tests/forecasting/persistencia_evidencia/`, prueba de control |
| 3.6 | Lectura del Parquet M1 sin cambiarlo | `Pipeline.ingest`, `ReserveCut`, generador | pruebas del pipeline y de control con entrada M1 |
| 3.7 | Trazabilidad, límites y auditoría | este documento, ADR-021, ADR-023 y documentos de cada capacidad | suite completa y corrida coordinada de integración |

Las rutas de código son relativas a `src/pred_engine/`. La plataforma consume
la evidencia con las operaciones M3 de su `DataRepository` (contrato de lectura
M3 v2 de pred-docs), sin recalcular métricas. El motor calcula al publicar M3
los datos que M4 muestra (`forecasting/persistencia_evidencia`); pred-platform
los lee y los presenta.

## Recuperación

```text
handoff inválido -> RECHAZADA
handoff válido  -> EN_CURSO
                   -> EVALUADA
                   -> SELECCIONADA
                   -> PUBLICADA
```

EN_CURSO solo ejecuta orígenes pendientes. Una falla conserva fechas, valores
NULL y causa, nunca ceros imputados. EVALUADA permite calcular métricas y
selección con los pronósticos durables. SELECCIONADA solo debe publicar.
PUBLICADA y RECHAZADA son terminales. Cambiar configuración exige otra
identidad. La confirmación de resultado y marcador es atómica.

## Evidencia científica

Se publican MAE, RMSE, MASE, ME y la razón de RMSE frente a Seasonal Naive por
candidato y ventana de toda la reserva. La política `3.4.4-bloques` fija antes
de abrir la reserva la fracción de selección (0,4) y los límites de los
bloques. Selecciona por mediana de la razón dentro de cada categoría, con
compuerta de línea base y desempate por simplicidad, solo en el bloque de
selección. Los cinco veredictos y las métricas agregadas leen el bloque de
prueba y permanecen visibles por SKU.

HLN-DM acompaña esas métricas en el bloque de prueba, con Benjamini-Hochberg
dentro de cada categoría y los conteos de Benjamini-Yekutieli como
sensibilidad. Cada SKU probado lleva el intervalo de la razón que invierte la
prueba. `--dm-min-origins` fija el mínimo de orígenes comunes antes de abrir
la reserva; el valor inicial es 30. La prueba solo usa datos reales y H
coincide con el horizonte de cada ventana. Una muestra insuficiente produce
una causa sin p-valor. La prueba no cambia el veredicto descriptivo y los
datos sintéticos nunca se prueban. Cada categoría lleva además la
confirmación de su campeón frente a cada familia competidora (Wilcoxon,
intersección-unión, Holm entre categorías e intervalo bootstrap por bloques de
días), la mejor familia que no es Chronos-2 y la selección de robustez en los
pliegues L3.

La selección lee solo el bloque de selección y los veredictos solo el bloque
de prueba, con un embargo de H − 1 orígenes entre ambos. La evidencia sigue
siendo retrospectiva sobre un solo corte t*. ADR-021 y ADR-023 documentan los
límites de la evidencia retrospectiva. La significancia del grupo final de
tres corridas se calcula con la regla de ADR-023, decisión 10.

## Aceptación del hito

La revisión técnica debe comprobar la suite completa con cobertura >= 80 %,
la compatibilidad de las migraciones de ambos paquetes y una corrida conjunta
con base central temporal, múltiples SKU, reanudación, actualización de una
versión pendiente y rechazo de una base ausente. También debe medir tiempo,
CPU, memoria y costo de reinicio en el equipo efectivo. No se usa VRAM en el
catálogo CPU de este hito. Los pronósticos de L4 corren por SKU en el pool de
`--workers`, con BLAS de una hebra; la evaluación, la selección y la
publicación corren en el proceso principal, que es el único escritor de
SQLite.

La firma del líder de ingeniería, la aprobación de otro fundador, la fusión y el cierre de
las tareas del Hub son actos posteriores de aceptación. Este documento no
sustituye esas autorizaciones.
