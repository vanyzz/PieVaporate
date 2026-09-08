# vaporate

Полная реимплементация [pyvaporate](https://github.com/ashtonmv/pyvaporate)
(TAPSim + LAMMPS для полевого испарения нанокончика), написанная с нуля под
современный LAMMPS и ветку TapSim_emission. Оригинал 2018 года не работает:
`units real` вместо `metal`, удалённый `pair_style meam/c`, гигантские
`group id ...`, зависимость от устаревших API.

## Что делает (та же схема, что у pyvaporate)

1. **Шаг 0.** Эмиттер строится (ASE, BCC/FCC/SC, ориентация, цилиндр +
   полусфера, вакуумная оболочка, дно-электрод) или импортируется. `meshgen`
   запускается **один раз за весь прогон**. Начальная разметка ID по
   координационным числам, опциональная стартовая релаксация поверхности.
2. **Шаг N.** `tapsim evaporation` испаряет `events_per_step` атомов →
   испарённые узлы становятся вакуумом (ID 0, узлы не удаляются, номера
   стабильны) → LAMMPS релаксирует подвижную зону → пересчёт координационных
   чисел → каждому атому ID = base + CN, у каждого ID своё
   `EVAPORATION_FIELD_STRENGTH` из `e_fields` (site-specific поля pyvaporate).
   Атомы с CN=0 (оторвавшиеся) переводятся в вакуум.
3. **Итог:** `run_stats.csv` по шагам, `final_mesh.txt`, детекторная карта.

## Установка

```bash
pip install numpy scipy pyyaml ase matplotlib
# пакет: просто положите каталог vaporate/ рядом или добавьте в PYTHONPATH
```

## Миграция со старого эмиттера (a = 5.0 Å)

Вариант A (рекомендую): пересобрать с нуля — в `setup.yaml` укажите
`lattice_constant: 3.165`, `source.node_file: none`. Никакого SCALE в
пайплайне больше не существует: обе программы работают в одной физической
геометрии.

Вариант B: одноразово отмасштабировать готовый файл (масштабируются ВСЕ
узлы, включая вакуум и дно — геометрия остаётся самоподобной):

```bash
python3 -m vaporate scale-emitter emitter_old.txt emitter_phys.txt 0.633
```

и указать `source.node_file: emitter_phys.txt`.

## Запуск

```bash
python3 -m vaporate run setup.yaml            # весь цикл
python3 -m vaporate detector-map ~/simulation/vaporate_run -o map.png
python3 -m vaporate xyz ~/simulation/vaporate_run   # снапшоты для OVITO

# визуализация и анимация (по готовому прогону, ничего не пересчитывает)
python3 -m vaporate summary    ~/simulation/run_prod -o summary.png
python3 -m vaporate origin-map ~/simulation/run_prod -o origin.png
python3 -m vaporate profiles   ~/simulation/run_prod -o profiles.png
python3 -m vaporate animate    ~/simulation/run_prod --every 4 --fps 10
pytest tests/ -v                              # тесты, бинарники не нужны
```

## Возобновление и продление прогона

Состояние сохраняется в `state.json` после каждого шага. Если прогон упал
или был прерван (Ctrl+C, свет, OOM) — просто запустите ту же команду ещё
раз: meshgen и завершённые шаги не пересчитываются, недоделанный шаг
переделывается с нуля.

```bash
python3 -m vaporate run setup.yaml            # продолжит с места падения
python3 -m vaporate run setup.yaml --restart  # принудительно с нуля
```

Продление законченного прогона: увеличьте `total_events` в setup.yaml и
запустите снова — испарение продолжится с последней сетки. Использованный
конфиг каждого прогона сохраняется в `config_used.yaml` (воспроизводимость).

Для сравнения «с MD / без MD» сделайте два прогона с `lammps.enabled:
true/false` при одинаковом `random_seed` — остальной пайплайн идентичен.

## Ключевые отличия от pyvaporate (и от run_simulation.py)

| Проблема | Здесь |
|---|---|
| `units real` + `meam/c` | `units metal` + `pair_style meam`, `boundary f f f` до `read_data` |
| meshgen на каждом шаге (зависал на 1.45M узлов) | meshgen ровно один раз; узлы никогда не переупорядочиваются |
| сопоставление испарённых по порядку строк | явные номера узлов + сверка координат из `results_data`; при расхождении — ошибка, а не тихая порча сетки |
| `group inner id <сотни тысяч id>` | заморозка через типы атомов + `fix setforce` |
| в LAMMPS едут все 672k атомов | только подвижная зона + буфер 8 Å — силы на подвижных точные, счёт быстрее на порядки |
| `fix nvt` во время `minimize` (игнорируется) | нет; термостат — отдельная опциональная МД-стадия |
| SCALE=0.633 на каждом обмене координатами | масштабирования нет вообще; проверка на шаге 0: если все CN=0 — решётка нефизична, прогон останавливается |
| несортированный dump | `write_dump ... modify sort id` + контроль: замороженные сместились >1e-6 Å → ошибка |
| остановка минимизации молча | разбор критерия остановки: linesearch/maxiter — внятное предупреждение |

## Структура

```
vaporate/
  config.py      дефолты + setup.yaml (схема совместима с pyvaporate)
  nodefile.py    node-файлы TAPSim: табуляция, флаги заголовка, номера узлов
  neighbors.py   cKDTree: координационные числа, буфер, сопоставление точек
  builder.py     эмиттер с нуля / из ячейки; scale-emitter
  meshgen.py     meshgen.ini, mesh.cfg (ID = base+CN, поля из e_fields)
  tapsim.py      запуск испарения, разбор results_data, пометка испарённых
  lammps.py      выбор подвижной зоны, data/in-файлы, запуск, обратная связь
  pipeline.py    оркестрация шагов, run_stats.csv
  postprocess.py детекторная карта (PNG + detector_hits.csv)
tests/           13 тестов, включая сквозной прогон на заглушках бинарников
```
