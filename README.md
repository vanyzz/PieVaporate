# PieVaporate

Полная реимплементация [pyvaporate](https://github.com/ashtonmv/pyvaporate)
(TAPSim + LAMMPS для полевого испарения нанокончика), написанная с нуля под
современный LAMMPS и TapSim.

## Запуск

```bash
python3 -m vaporate run setup.yaml            # весь цикл

# тест без TapSim и LAMMPS
pytest tests/ -v

# визуализация на детекторе
python3 -m vaporate detector-map ~/simulation/vaporate_run -o map.png
python3 -m vaporate xyz ~/simulation/vaporate_run   # снапшоты для OVITO

# визуализация и анимация (по готовому прогону, ничего не пересчитывает)
python3 -m vaporate summary    ~/simulation/run_prod -o summary.png
python3 -m vaporate origin-map ~/simulation/run_prod -o origin.png
python3 -m vaporate profiles   ~/simulation/run_prod -o profiles.png
python3 -m vaporate animate    ~/simulation/run_prod --every 4 --fps 10
```

## Возобновление и продление прогона

Состояние сохраняется в `state.json` после каждого шага. Если прогон упал
или был прерван — можно просто запустите ту же команду ещё
раз: meshgen и завершённые шаги не пересчитываются, недоделанный шаг
переделывается с нуля.

```bash
python3 -m vaporate run setup.yaml            # продолжит с места падения
python3 -m vaporate run setup.yaml --restart  # принудительно с нуля
```

Можно продлить законченный прогон: увеличить `total_events` в setup.yaml и
запустить снова — испарение продолжится с последней сетки. Использованный
конфиг каждого прогона сохраняется в `config_used.yaml`.

Для сравнения «с MD / без MD» нужно сделать два прогона с `lammps.enabled:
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
