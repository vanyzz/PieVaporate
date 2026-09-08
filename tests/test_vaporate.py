"""Тесты vaporate. Запуск: pytest tests/ -v (бинарники TAPSim/LAMMPS не нужны).

Сквозной тест поднимает фиктивные meshgen/tapsim/lmp и прогоняет весь
пайплайн на маленьком вольфрамовом кончике.
"""

import json
import os
import stat
import sys
import textwrap

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vaporate.builder import build_emitter, scale_node_file
from vaporate.config import DEFAULTS, element_base_ids, load_config, resolve_events
from vaporate.lammps import (build_subset, read_dump, select_mobile,
                             write_data_file, write_input_file)
from vaporate.meshgen import write_mesh_cfg
from vaporate.neighbors import coordination_numbers, match_points
from vaporate.nodefile import NodeFile
from vaporate.pipeline import Pipeline
from vaporate.tapsim import EvaporationRecord, mark_evaporated

A_W = 3.165  # ангстремы


# ----------------------------------------------------------------------
def small_config(tmp_path, **overrides):
    import copy
    cfg = copy.deepcopy(DEFAULTS)
    cfg["workdir"] = str(tmp_path / "run")
    cfg["emitter"]["lattice_constant"] = A_W
    cfg["emitter"]["radius"] = 12.0
    cfg["emitter"]["side_height"] = 8.0
    cfg["emitter"]["vacuum_radius"] = 8.0
    cfg["evaporation"]["total_events"] = 6
    cfg["evaporation"]["events_per_step"] = 3
    for key, val in overrides.items():
        cfg[key] = val
    return cfg


def bcc_block(a=A_W, n=6):
    """Куб BCC n x n x n ячеек, координаты в метрах."""
    base = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    cells = np.array([[i, j, k] for i in range(n) for j in range(n)
                      for k in range(n)], dtype=float)
    pts = (cells[:, None, :] + base[None, :, :]).reshape(-1, 3) * a
    return pts * 1e-10


# ---------------------------------------------------------------- nodefile
def test_nodefile_roundtrip(tmp_path):
    coords = bcc_block(n=3)
    ids = np.full(len(coords), 10)
    ids[:5] = 0
    nf = NodeFile(coords, ids, comments=["# 10=W"])
    path = tmp_path / "nodes.txt"
    nf.write(path, with_numbers=True)

    nf2 = NodeFile.read(path)
    assert nf2.n_nodes == nf.n_nodes
    assert np.allclose(nf2.coords, nf.coords, rtol=0, atol=1e-18)
    assert np.array_equal(nf2.ids, nf.ids)
    assert np.array_equal(nf2.numbers, np.arange(1, nf.n_nodes + 1))
    assert nf2.comments == ["# 10=W"]
    # табуляция обязательна для TAPSim
    body = open(path).readlines()[1]
    assert "\t" in body


def test_nodefile_without_numbers(tmp_path):
    coords = bcc_block(n=2)
    nf = NodeFile(coords, np.full(len(coords), 10))
    path = tmp_path / "n.txt"
    nf.write(path, with_numbers=False)
    header = open(path).readline().split()
    assert header[:1] == ["ASCII"] and header[2] == "0"
    nf2 = NodeFile.read(path)
    assert nf2.numbers is None
    nf2.ensure_numbers()
    assert nf2.numbers[0] == 1  # как нумерует сам TAPSim


# ---------------------------------------------------------------- neighbors
def test_bulk_bcc_coordination():
    coords_a = bcc_block(n=6) * 1e10
    cn = coordination_numbers(coords_a, cutoff=3.0)
    center = np.linalg.norm(coords_a - coords_a.mean(axis=0), axis=1).argmin()
    assert cn[center] == 8  # 1-я коорд. сфера BCC: 8 соседей на a*sqrt(3)/2
    assert cn.max() == 8


def test_match_points():
    ref = bcc_block(n=3)
    idx, dist = match_points(ref, ref[[5, 17]])
    assert list(idx) == [5, 17]
    assert dist.max() < 1e-15


# ---------------------------------------------------------------- builder
def test_build_emitter_physical_lattice(tmp_path):
    cfg = small_config(tmp_path)
    nf = build_emitter(cfg, {"W": 10})
    assert set(np.unique(nf.ids)) == {0, 2, 10}
    atoms = nf.coords[nf.ids == 10] * 1e10
    assert len(atoms) > 100
    # ближайшее межатомное расстояние = a*sqrt(3)/2 (физический W!)
    _, d = match_points(atoms, atoms + 1e-4)  # сдвиг чтобы не найти сам себя
    tree_d = coordination_numbers(atoms, cutoff=2.9)
    assert tree_d.max() == 8
    nn = A_W * np.sqrt(3) / 2
    from scipy.spatial import cKDTree
    dist, _ = cKDTree(atoms).query(atoms, k=2)
    assert abs(dist[:, 1].min() - nn) < 1e-6


def test_scale_node_file(tmp_path):
    coords = bcc_block(a=5.0, n=3)
    nf = NodeFile(coords, np.full(len(coords), 10))
    p_in, p_out = tmp_path / "a.txt", tmp_path / "b.txt"
    nf.write(p_in, with_numbers=True)
    scale_node_file(p_in, p_out, 3.165 / 5.0)
    nf2 = NodeFile.read(p_out)
    dist_a = np.linalg.norm(nf2.coords[1] - nf2.coords[0]) * 1e10
    assert abs(dist_a - A_W * np.sqrt(3) / 2) < 1e-6


# ---------------------------------------------------------------- mesh.cfg
def test_mesh_cfg_per_cn_fields(tmp_path):
    cfg = small_config(tmp_path)
    path = tmp_path / "mesh.cfg"
    write_mesh_cfg(path, cfg, element_base_ids(cfg))
    text = open(path).read()
    for cn in range(10):
        assert f"ID = {10 + cn}\n" in text
        assert f"NAME = W_{cn}\n" in text
    assert "EVAPORATION_FIELD_STRENGTH = 2.70000e-08" in text  # CN=1
    assert "TEMPERATURE = 0.00000e+00" in text
    assert text.startswith("ASCII")


# ---------------------------------------------------------------- tapsim
def test_mark_evaporated_by_number_and_coords(tmp_path):
    import logging
    coords = bcc_block(n=3)
    nf = NodeFile(coords, np.full(len(coords), 12))
    nf.ensure_numbers()
    rec_ok = EvaporationRecord(number=5, node_id=12, start=coords[4].copy(),
                               stop=np.zeros(3), extra=[])
    # number врёт, но координаты укажут узел 10 (проверка fallback)
    rec_bad = EvaporationRecord(number=99999, node_id=12,
                                start=coords[10].copy(),
                                stop=np.zeros(3), extra=[])
    log = logging.getLogger("test")
    evap = mark_evaporated(nf, [rec_ok, rec_bad], log)
    assert sorted(evap) == [4, 10]
    assert nf.ids[4] == 0 and nf.ids[10] == 0
    assert nf.ids.sum() == 12 * (len(coords) - 2)


# ---------------------------------------------------------------- lammps io
def test_data_and_dump_roundtrip(tmp_path):
    coords_a = bcc_block(n=3) * 1e10
    types = np.ones(len(coords_a), dtype=int)
    types[::2] = 2
    write_data_file(tmp_path / "data.emitter", coords_a, types,
                    [183.85, 183.85])
    text = open(tmp_path / "data.emitter").read()
    assert f"{len(coords_a)} atoms" in text and "2 atom types" in text

    dump = tmp_path / "relaxed.dump"
    with open(dump, "w") as f:
        f.write("ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n")
        f.write(f"{len(coords_a)}\n")
        f.write("ITEM: BOX BOUNDS ff ff ff\n0 1\n0 1\n0 1\n")
        f.write("ITEM: ATOMS id type x y z\n")
        for i, c in enumerate(coords_a):
            f.write(f"{i + 1} {types[i]} {c[0]:.10f} {c[1]:.10f} {c[2]:.10f}\n")
    back = read_dump(dump)
    assert np.allclose(back, coords_a, atol=1e-9)


def test_input_file_modern_lammps(tmp_path):
    cfg = small_config(tmp_path)
    write_input_file(tmp_path / "in.relax", cfg["lammps"], ["W"],
                     has_frozen=True)
    text = open(tmp_path / "in.relax").read()
    assert "units metal" in text
    assert "pair_style meam\n" in text
    assert "meam/c" not in text
    assert text.index("boundary f f f") < text.index("read_data")
    assert "fix hold frozen setforce 0.0 0.0 0.0" in text
    assert "nvt" not in text.split("min_style")[1]  # нет термостата в минимизации
    assert "modify sort id" in text


def test_select_mobile_modes(tmp_path):
    coords_a = bcc_block(n=6) * 1e10
    cn = coordination_numbers(coords_a, 3.0)
    m_cfg = dict(DEFAULTS["lammps"]["mobile"], mode="surface_apex",
                 apex_depth=5.0)
    mobile = select_mobile(coords_a, cn, m_cfg)
    assert mobile.any() and not mobile.all()
    z = coords_a[:, 2]
    assert (z[mobile] > z.max() - 5.0).all()
    assert (cn[mobile] < 8).all()
    subset = build_subset(coords_a, mobile, buffer_a=6.0)
    assert len(subset) > mobile.sum()  # буфер добавил замороженных


# ---------------------------------------------------------------- e2e
STUB_MESHGEN = """#!/usr/bin/env python3
import sys
# meshgen-заглушка: копирует node-файл (вход уже валиден), флаги игнорирует
src, dst = sys.argv[1], sys.argv[2]
open(dst, "w").write(open(src).read())
open("meshgen_calls.txt", "a").write("call\\n")
print("stub meshgen ok")
"""

STUB_TAPSIM = """#!/usr/bin/env python3
import sys
cfg, mesh = sys.argv[2], sys.argv[3]
limit = int([a for a in sys.argv if a.startswith("--event-limit=")][0].split("=")[1])
lines = open(mesh).read().splitlines()
n, with_num = int(lines[0].split()[1]), bool(int(lines[0].split()[2]))
atoms = []
for i, line in enumerate(lines[1:1 + n]):
    c = line.split("\\t")
    if int(c[3]) >= 10:
        atoms.append((float(c[2]), i, c))
atoms.sort(reverse=True)  # самые верхние испаряются первыми
with open("results_data.00000001", "w") as f:
    f.write("# stub results\\nASCII\\n")
    for k, (z, i, c) in enumerate(atoms[:limit]):
        num = c[4] if with_num else str(i + 1)
        row = [str(k), c[3], num, "1.0e-33", c[0], c[1], c[2],
               "0.01", "0.01", "0.5", "1.5e12", "1.0", "1000.0"]
        f.write(" ".join(row) + "\\n")
print("stub tapsim ok")
"""

STUB_LAMMPS = """#!/usr/bin/env python3
import sys
# lmp-заглушка: подвижные типы (1..E) сдвигает на 0.01 A по z, читает data
args = sys.argv[1:]
logname = args[args.index("-l") + 1]
lines = open("data.emitter").read().splitlines()
n = int(lines[2].split()[0]); ntypes = int(lines[3].split()[0])
start = lines.index("Atoms # atomic") + 2
n_mobile_types = ntypes if ntypes == 1 else ntypes // 2
rows = []
for line in lines[start:start + n]:
    c = line.split()
    i, t = int(c[0]), int(c[1])
    x, y, z = float(c[2]), float(c[3]), float(c[4])
    if t <= n_mobile_types:
        z += 0.01
    rows.append((i, t, x, y, z))
with open("relaxed.dump", "w") as f:
    f.write("ITEM: TIMESTEP\\n0\\nITEM: NUMBER OF ATOMS\\n%d\\n" % n)
    f.write("ITEM: BOX BOUNDS ff ff ff\\n0 1\\n0 1\\n0 1\\n")
    f.write("ITEM: ATOMS id type x y z\\n")
    for r in sorted(rows):
        f.write("%d %d %.10f %.10f %.10f\\n" % r)
with open(logname, "w") as f:
    f.write("Minimization stats:\\n")
    f.write("  Stopping criterion = force tolerance\\n")
    f.write("  Force two-norm initial, final = 13.0 1e-07\\n")
print("stub lammps ok")
"""


def _make_stub(path, text):
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)


def test_full_pipeline_with_stubs(tmp_path):
    bins = tmp_path / "bin"
    bins.mkdir()
    _make_stub(bins / "meshgen", STUB_MESHGEN)
    _make_stub(bins / "tapsim", STUB_TAPSIM)
    _make_stub(bins / "lmp", STUB_LAMMPS)

    cfg = small_config(tmp_path)
    cfg["evaporation"]["meshgen_bin"] = str(bins / "meshgen")
    cfg["evaporation"]["tapsim_bin"] = str(bins / "tapsim")
    cfg["lammps"]["bin"] = str(bins / "lmp")
    cfg["lammps"]["mobile"]["mode"] = "surface_apex"
    cfg["lammps"]["mobile"]["apex_depth"] = 10.0

    pipe = Pipeline(cfg)
    pipe.run()

    n0 = pipe.n_atoms_initial
    total_evaporated = sum(s["evaporated"] for s in pipe.stats)
    total_lost = sum(s["lost_cn0"] for s in pipe.stats)
    assert total_evaporated == 6
    assert pipe.mesh.n_atoms == n0 - total_evaporated - total_lost
    assert (tmp_path / "run" / "run_stats.csv").exists()
    assert (tmp_path / "run" / "final_mesh.txt").exists()
    # mesh шага 2 читается и номера узлов стабильны
    m1 = NodeFile.read(tmp_path / "run" / "step_001" / "mesh.txt")
    m2 = NodeFile.read(tmp_path / "run" / "step_002" / "mesh.txt")
    assert np.array_equal(m1.numbers, m2.numbers)
    assert m1.n_nodes == m2.n_nodes  # узлы не удаляются, а становятся вакуумом
    # подвижные атомы реально сдвинулись (заглушка LAMMPS двигает на 0.01 A)
    assert any(s["max_disp_A"] >= 0.0099 for s in pipe.stats)

    # детекторная карта
    from vaporate.postprocess import collect_hits
    hits = collect_hits(tmp_path / "run")
    assert len(hits) == 6


def test_resolve_events():
    assert resolve_events("10%", 250) == 25
    assert resolve_events(7, 100) == 7
    assert resolve_events("0.1%", 100) == 1


def test_resume_and_extend_with_stubs(tmp_path):
    """Падение после шага 1 -> возобновление без meshgen; потом продление."""
    bins = tmp_path / "bin"
    bins.mkdir()
    _make_stub(bins / "meshgen", STUB_MESHGEN)
    _make_stub(bins / "tapsim", STUB_TAPSIM)
    _make_stub(bins / "lmp", STUB_LAMMPS)

    def make_cfg(total):
        cfg = small_config(tmp_path)
        cfg["evaporation"]["meshgen_bin"] = str(bins / "meshgen")
        cfg["evaporation"]["tapsim_bin"] = str(bins / "tapsim")
        cfg["lammps"]["bin"] = str(bins / "lmp")
        cfg["evaporation"]["total_events"] = total
        cfg["evaporation"]["events_per_step"] = 3
        return cfg

    # "упали" после первого шага: выполняем step0 + step 1 вручную
    pipe = Pipeline(make_cfg(6))
    pipe.step0()
    pipe.events_per_step = 3
    pipe.step(1)
    pipe._save_state(1)
    run_dir = tmp_path / "run"
    calls_file = run_dir / "step_000" / "meshgen_calls.txt"
    assert calls_file.read_text().count("call") == 1

    # возобновление: доделывает только шаг 2, meshgen не трогает
    pipe2 = Pipeline(make_cfg(6))
    pipe2.run()
    assert calls_file.read_text().count("call") == 1
    assert [int(s["step"]) for s in pipe2.stats] == [1, 2]
    total_evap = sum(int(s["evaporated"]) for s in pipe2.stats)
    assert total_evap == 6
    assert (run_dir / "final_mesh.txt").exists()

    # запуск поверх завершённого прогона — ничего не делает
    pipe3 = Pipeline(make_cfg(6))
    pipe3.run()
    assert calls_file.read_text().count("call") == 1

    # продление: total_events 6 -> 12 добавляет шаги 3 и 4
    pipe4 = Pipeline(make_cfg(12))
    pipe4.run()
    assert calls_file.read_text().count("call") == 1
    assert [int(s["step"]) for s in pipe4.stats] == [1, 2, 3, 4]
    n0 = json.load(open(run_dir / "state.json"))["n_atoms_initial"]
    lost = sum(int(s["lost_cn0"]) for s in pipe4.stats)
    assert pipe4.mesh.n_atoms == n0 - 12 - lost

    # config_used.yaml сохранён для воспроизводимости
    assert (run_dir / "config_used.yaml").exists()


def test_export_xyz_after_run(tmp_path):
    bins = tmp_path / "bin"
    bins.mkdir()
    _make_stub(bins / "meshgen", STUB_MESHGEN)
    _make_stub(bins / "tapsim", STUB_TAPSIM)
    _make_stub(bins / "lmp", STUB_LAMMPS)
    cfg = small_config(tmp_path)
    cfg["evaporation"]["meshgen_bin"] = str(bins / "meshgen")
    cfg["evaporation"]["tapsim_bin"] = str(bins / "tapsim")
    cfg["lammps"]["bin"] = str(bins / "lmp")
    Pipeline(cfg).run()

    from vaporate.postprocess import export_xyz
    paths = export_xyz(tmp_path / "run")
    assert len(paths) == 3  # step_000 + два шага
    first = open(paths[0]).read().splitlines()
    assert int(first[0]) > 100 and first[2].startswith("W ")
