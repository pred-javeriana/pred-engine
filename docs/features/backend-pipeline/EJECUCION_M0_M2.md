# Ejecución M0 → M1 → M2

Guía de operación de la ruta completa: la Fase 0 genera el panel sintético
(M0), L1 lo ingiere y clasifica (M1) y L2-L3 seleccionan, ajustan y pronostican
cada SKU (M2). Las decisiones de diseño están en ADR-016, ADR-017, ADR-018,
ADR-019 y ADR-020.

## Comando

La plataforma debe crear primero la base central mediante su migrador. El CLI
actual también ejecuta M3 y aplica sus migraciones pendientes en esa base;
los detalles de evaluación están en [M3](../3.Evaluacion/README.md).

```bash
uv sync --frozen --extra dev --extra foundation
uv run --frozen pred-engine run --seed-csv inventory_data.csv --data-root data --db-path data/pred.db \
  --m0-metodo mbb-directo \
  --m0-columna sku_id=Item_ID --m0-columna timestamp=Date \
  --m0-columna demand_qty=Avg_Usage_Per_Day \
  --m0-columna lead_time_days=Restock_Lead_Time
```

`inventory_data.csv` es el inventario del conjunto Kaggle "Hospital Supply
Chain" (semilla 0.1 del hub). Otras entradas posibles:

- `--csv panel.csv`: un panel canónico ya generado (por ejemplo, la salida de
  `pred-engine-fase0`).
- `--parquet data/processed/panel.parquet`: un artefacto 1.4 ya clasificado.

## Qué hace cada módulo

1. **M0 (Fase 0).** Lleva la semilla a calendario diario, genera
   `--m0-n-series` réplicas por SKU con el método elegido, aplica las leyes
   físicas, exige paridad del 5 % en media y varianza y deposita
   `data/raw/panel_sintetico_fase0.csv` (WORM, 0444) con su bitácora en
   `data/logs/`. Repetir el comando reutiliza el artefacto si la configuración
   no cambió; con otra configuración falla por WORM y hay que usar otro
   `--m0-nombre` u otro `--data-root`. Si el proceso cayó después de depositar el
   panel y antes de su bitácora, repetir el comando regenera el panel y adopta el
   depositado solo si los bytes son iguales.
2. **M1 (L1).** Valida el contrato, calcula el corte t* una sola vez desde
   el calendario completo (los últimos `ceil(0.2 × días)` días quedan reservados
   para M3, ADR-019), excluye con causa ("lanzado despues del corte") los productos
   sin demanda positiva hasta t*, clasifica cada SKU admitido (Syntetos-Boylan) y
   publica `data/processed/panel_sintetico_fase0.parquet` (contrato 1.4) guardando
   t* y las exclusiones en los metadatos de esquema `pred_engine`.
3. **M2 (L2-L3).** Consume t* y las exclusiones directamente de los metadatos
   del archivo Parquet (sin recalcular t*), registra los excluidos de L1 como
   'sin historia admisible: lanzado despues del corte' y corre cada SKU × familia
   admitido como unidad: HPO (TPE + ASHA sobre walk-forward), ajuste final en la
   historia admisible y pronóstico de los días reservados. El HPO solo elige
   configuraciones que ajustan en todas las ventanas, y un pronóstico final
   degenerado (regla #3) hace fallar su unidad (ADR-020). Al cerrar L2, un SKU
   con una sola familia evaluable sale de la competencia con
   `eligibility.fewer_than_two_families` (ADR-023) y queda en `exclusions`, sea
   cual sea el número de familias enrutadas.
   L3 evalúa cada candidato con walk-forward causal; para SARIMA reutiliza el
   del HPO cuando vale (ver Paralelismo).

## Opciones de M2

| Opción | Por defecto | Efecto |
| --- | --- | --- |
| `--families` | `classical ml dl foundation` | Subconjunto de la matriz de enrutamiento. Si la política no asigna ninguna familia configurada a la clase de un SKU (por ejemplo, `lumpy` con `ml dl`), L2 excluye ese SKU con su clase y política como causa, sin perder los demás SKU. Si todos quedan excluidos, L2 termina sin resultados. `foundation` requiere el extra `foundation` y los pesos de Chronos-2. Si Chronos-2 no carga, la corrida termina con código 1 antes de L1. Con una sola familia ningún SKU compite en M3: la regla de dos familias excluye cada SKU que entrega su candidato y M3 juzga `FALLO_TECNICO` al que no lo entrega. Si ninguna unidad falla, la corrida termina en L2 con código 1 y sus causas. |
| `--no-foundation` | apagada | Corre sin la familia `foundation`, igual que `--families classical ml dl`; para equipos sin el extra `foundation` o con poca memoria. Los SKU `lumpy` quedan con la familia clásica sola y no compiten en M3. No se combina con `--families`. |
| `--trials` | presupuesto por perfil | Trials de HPO por estudio; con presupuestos chicos algunos SKU pueden quedar sin trial completo. |
| `--workers` | núcleos - 1 | Procesos para las unidades de L2 y L3 y para los pronósticos por SKU de L4. |
| `--min-train`, `--horizon`, `--step`, `--seasonality`, `--metric` | 40, 7, 7, 7, rmse | Ventanas walk-forward del HPO y de L3. |
| `--seed` | 0 | Semilla del HPO y de los modelos. |
| `--runs-dir`, `--run-id` | `data/runs`, derivado | Ubicación e identidad de la corrida. |
| `--telemetry-interval` | 1 | Segundos entre muestras de CPU y memoria en `recursos.jsonl`; `0` desactiva el muestreo. No forma parte de la identidad de la corrida. |

Las opciones de la Fase 0 son las de `pred-engine-fase0` con el prefijo
`--m0-` (por ejemplo, `--m0-metodo`, `--m0-n-series`, `--m0-seed`). Con
`--m0-minimo-filas` (por defecto 50 000) la Fase 0 rechaza un panel con menos
filas que ese mínimo; con una semilla chica hay que bajarlo o la corrida falla.

## Artefactos de la corrida

Todo queda en `data/runs/{run_id}/`:

| Archivo | Contenido |
| --- | --- |
| `corrida.json` | Entradas (semilla, artefacto M0, Parquet M1, hashes y filas), opciones, evaluacion (`evaluation`: agregacion y recorte), resumen de etapas, inicio y fin de cada etapa (`stage_times`), corte t*, exclusiones, fallas, evidencia de paralelismo, tiempo de pared, resumen del muestreo de recursos (`telemetry`), versiones de librerías y la procedencia de cada candidato (perfil, política, referencia al estudio HPO y su evidencia). |
| `candidatos.json` | Manifiesto de candidatos para M3 (ADR-03-004), el que valida `forecasting.adaptador_candidatos`: contexto de partición (huella del Parquet de M1, t* y fracción reservada), y configuración completa, semilla e identidad de cada candidato. |
| `pronosticos.parquet` | Pronóstico diario de cada candidato para los días reservados (`sku_id`, `sku_class`, `familia`, `modelo`, `timestamp`, `pronostico`). |
| `evaluacion.parquet` | Métrica agregada walk-forward y medias de MAE, RMSE, sMAPE y MASE por candidato. |
| `walk_forward.parquet` | Valor real y pronóstico de cada día de cada ventana walk-forward. |
| `seleccion.jsonl` | Selección por SKU (`pred-engine.seleccion/1`): una línea por SKU con las cuatro familias, su estado, la evidencia de la configuración elegida, los ensayos del HPO (completados, podados y fallidos, con su motivo) y las ventanas del walk-forward con sus métricas. Se escribe al terminar L2, aunque L3 falle. |
| `unidades.jsonl` | Traza de modelos: una línea por unidad de L2 o L3 con etapa, SKU, familia, modelo (`sarima`, `lightgbm`, `mlp` o `chronos2`), estado, pid, inicio, fin, segundos, segundos de CPU y error. |
| `recursos.jsonl` | CPU (en núcleos) y memoria residente cada `--telemetry-interval` segundos, del proceso principal, de cada proceso del pool y de la máquina. |
| `hpo/` | Manifiesto y trials de cada estudio HPO (control de reanudación 2.9). |

El `run_id` se deriva del hash de la entrada, de las opciones y de la huella
del código fuente. El mismo comando con el mismo código siempre apunta a la
misma corrida.

## Paralelismo

Cada unidad registra su pid y su intervalo. `corrida.json` resume, por etapa,
los procesos distintos, la concurrencia máxima observada y la aceleración
(tiempo de cómputo sumado dividido por el tiempo de pared del tramo). Los
procesos se crean con `spawn` y BLAS de una hebra, así que cada unidad usa un
núcleo. Con `--workers 1` las unidades corren en el proceso principal con el
mismo límite: `threadpoolctl` baja a una hebra las bibliotecas de BLAS/OpenMP
ya cargadas y lo restaura al terminar la etapa.

L2 y L3 comparten un solo pool. Las unidades L3 de un SKU salen apenas
terminan todas sus unidades L2 y la regla de dos familias lo conserva, así que
ocupan los procesos que dejan libres las últimas unidades L2. Por eso sus
eventos en `progreso.jsonl` pueden llegar antes del `stage_started` y del
`planned` de L3. El L3 de SARIMA reutiliza el walk-forward que su HPO ya
calculó para la configuración ganadora, si el HPO usó los mismos ajustes que
L3 y L3 usa la misma fábrica nativa de SARIMA; si no, lo calcula de nuevo. Un fallo o una interrupción (SIGINT) cancela las
unidades que no empezaron y termina los procesos del pool, con la unidad que
estuvieran corriendo: ninguna unidad enviada empieza después. Una unidad
cortada no deja checkpoint y la reanudación la corre de nuevo.

En L4 (evaluación de M3), cada SKU es una unidad del mismo tipo de pool: un
proceso ajusta sus candidatos, genera sus pronósticos y su línea base, y
devuelve las unidades sin tocar SQLite. El proceso principal es el único
escritor: confirma las unidades de los candidatos de cada SKU con sus
marcadores en una transacción y la línea base del SKU en otra, en el orden de
los SKU, y después lee de SQLite un SKU a la vez
para calcular sus métricas. Los resultados no cambian con `--workers`. La
selección por categoría, la corrección BH y la publicación siguen en el
proceso principal sobre toda la corrida.

## Recursos y traza de modelos

Durante toda la corrida (L1-L4) una hebra del proceso principal toma una
muestra por segundo y la agrega a `recursos.jsonl` en el momento, así que si
la corrida muere (por ejemplo, por falta de memoria) las muestras previas
quedan en disco. Cada línea tiene `at`, `role`, `pid`, `cpu_cores` y `mem_mb`:

| `role` | `cpu_cores` | `mem_mb` |
| --- | --- | --- |
| `host` (solo la primera línea) | Núcleos lógicos de la máquina | Memoria total |
| `system` | Núcleos ocupados en toda la máquina | Memoria en uso (total menos disponible) |
| `main`, `worker`, `child` | Núcleos que usó el proceso desde la muestra anterior (1,0 = un núcleo) | Memoria residente (RSS) |

El RSS de varios procesos cuenta dos veces las páginas compartidas; la fila
`system` no. Un proceso que vive menos que el intervalo puede no aparecer en
ninguna muestra; su unidad sigue en `unidades.jsonl`. `corrida.json` resume el muestreo en `telemetry`: picos de CPU, de
RSS y de procesos del pool, y el costo propio de la hebra (`sampler_cpu_s` y
`sampler_ms_per_sample`).

El muestreo está activo por defecto porque su costo no se nota en la corrida.
Con 20 SKU y 8 procesos, dos pares de corridas con y sin muestreo tardaron lo
mismo (108 s frente a 108-111 s, dentro del ruido). La hebra usó 1,1 s de CPU
en esas corridas, unos 16 ms por muestra; casi todo ese tiempo es la búsqueda
de los procesos hijos.

Para ver una corrida terminada:

```bash
uv run pred-engine telemetry data/runs/{run_id}
```

El comando escribe `data/runs/{run_id}/telemetria.svg` (o la ruta de
`--output`): las etapas, la CPU y la memoria de la corrida frente a la máquina,
la memoria de cada proceso y una fila por proceso con cada unidad SKU × familia
de L2 y L3 coloreada por modelo. Pasar el puntero sobre una barra muestra SKU,
etapa, duración, CPU y estado. L4 no registra unidades por proceso
(`unidades.jsonl` solo tiene L2 y L3; sus `unit_finished` en `progreso.jsonl`
no traen proceso ni inicio), así que su banda lo dice en vez de quedar vacía. Sin `recursos.jsonl` el gráfico muestra solo etapas y
unidades.

## Fallas y reanudación

- Una unidad que falla (por ejemplo, un estudio sin trials completos) queda en
  `unidades.jsonl` y en `summary.failures` de `corrida.json` cuando L2 entrega su
  artefacto; el resto de la etapa sigue. El CLI usa el validador nativo, por lo
  que L2 conserva las unidades aunque todas fallen y M3 decide si puede continuar.
  En biblioteca sin validador nativo, si L2 no entrega candidatos, falla antes de
  entregar el artefacto: `unidades.jsonl` queda vacío y no hay `summary.failures`.
  `summary.exclusions` conserva todos los SKU que L2 excluyó, también los de L1.
  El mensaje de etapa conserva como máximo las cinco primeras causas. Los
  ensayos completos siguen en `hpo/`; `seleccion.jsonl` requiere que termine L2.
- Un fallo en el ajuste final o su predicción conserva la clase de excepción y
  agrega `configuracion=...` con la configuración elegida, no el espacio de búsqueda.
- Repetir el mismo comando retoma la corrida: los estudios HPO terminados se
  reconstruyen desde su manifiesto sin reentrenar, los interrumpidos continúan
  desde su último checkpoint y solo los que faltan arrancan de cero. L3 y el
  pronóstico inicial de M2 se reconstruyen. Las ventanas M3 ya confirmadas se
  leen de SQLite y no se recalculan. Una unidad L2 fallida se repite; si el
  reintento cambia qué SKU excluye la regla de dos familias, M3 conserva las
  exclusiones de la procedencia durable de su protocolo.
- Un estudio en estado `fallida` no se reabre (2.9); su unidad vuelve a fallar
  con `CorridaFallidaError`, que indica ese estado, pero no repite el motivo
  original. Los motivos originales quedan en `hpo/<estudio>/backend.jsonl`.
- Una evaluación M3 PUBLICADA es inmutable. Repetir el mismo comando después
  de reparar una falla reutiliza esa publicación con sus FALLO_TECNICO y los
  fallos L2 durables de los SKU que juzgó (`m3.n_fallos`). El código de salida es el del estado
  durable de la ejecución, no el del reintento: 8 si la publicación tuvo fallos, aunque ningún
  ajuste falle ahora, y 0 si fue limpia, aunque un ajuste falle ahora. Para obtener resultados
  nuevos, use un `--run-id` nuevo.
- Si faltan archivos exportados en `m3/`, repetir el comando repone solo esos archivos desde
  SQLite.
- Si cambia el código, cambia el `run_id`. La reanudación exige entrada,
  configuración y código compatibles. `--run-id` permite nombrar una corrida,
  no eludir esa comprobación.

## Códigos de salida

| Código | Significado |
| --- | --- |
| 0 | L1-L4 completas y evaluación M3 PUBLICADA. |
| 8 | Publicación completa con al menos un fallo técnico aislado: una unidad fallida de L1-L3 en `summary.failures` (aunque su SKU haya salido al cerrar L2), un fallo técnico contado en `m3.n_fallos` (L2 de la procedencia durable de un SKU que M3 juzga, 3.2 o ventanas de M3) o un veredicto FALLO_TECNICO, también el conservado en una publicación reutilizada. En una publicación reutilizada decide `ejecuciones.estado` (`completada_con_fallos`), no los fallos del reintento. |
| 1 | Error de entrada, base, identidad, Chronos-2 que no carga o etapa sin resultados. También cuando el operador detuvo la ejecución durante L4: M3 puede quedar PUBLICADA, pero la ejecución sigue `detenida`. |
| 7 | Solo para un pipeline de biblioteca sin validador configurado; el CLI requiere base central. |

## Corrida de referencia

La corrida de referencia usa la semilla Kaggle con `mbb-directo`, el
presupuesto por defecto, las cuatro familias por defecto y `--workers` igual
al número de núcleos menos uno.

- M0: 53 482 filas, 110 SKU (10 de la semilla y 100 sintéticos), ~90 % de días
  sin demanda, igual que la semilla.
- M1: con la historia hasta t*, 98 SKU `intermittent` y 12 `lumpy`;
  t* = 2025-11-04 y 100 días reservados.
- M2: cada SKU admitido corre como unidad en las familias que la política de
  enrutamiento le asigna. Las unidades que fallan lo hacen de forma aislada:
  quedan en `unidades.jsonl` y en `failures`, y la corrida termina con código
  de salida 8.
- El adaptador de M3 acepta los candidatos de `candidatos.json`. Cada
  candidato reconstruido desde el manifiesto y ajustado con la historia
  admisible reproduce exactamente el pronóstico de M2.
- Repetir el comando reconstruye los estudios terminados sin reentrenar, no
  reabre los estudios fallidos, no modifica ningún archivo de `hpo/` y escribe
  los mismos candidatos y el mismo contexto en `candidatos.json`; solo cambia
  `emitido_en`.

## Límites conocidos

- Con la semilla Kaggle la política no enruta DL: DL solo aplica a SKU
  `smooth` y `erratic`.
- Con `--no-foundation`, la política 2.2 enruta los SKU `lumpy` solo a la
  familia clásica, así que ningún SKU `lumpy` compite en M3. Si su unidad
  clásica entrega candidato, el SKU sale con
  `eligibility.fewer_than_two_families`. Si falla, el SKU queda sin candidato
  y M3 lo juzga `FALLO_TECNICO`. Elegir el siguiente trial elegible cuando el
  ganador falla en L2 es una decisión pendiente (ADR-020).
- La corrida actual ejecuta L4/M3 con ventanas reservadas, recuperación y
  publicación en la base central. La interfaz visual M4 no forma parte de
  esta ruta.
