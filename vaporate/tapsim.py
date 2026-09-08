"""Запуск tapsim evaporation и разбор results_data.

Колонки results_data (logResults.cpp): index, id, number, voltage,
startX..Z, stopX..Z, tof, probability, potentialBefore.

Испарённые атомы сопоставляются по номеру узла; дополнительно
сверяются стартовые координаты, при расхождении поднимается ошибка.
"""

import glob
import os
import subprocess

import numpy as np

from vaporate.neighbors import match_points


class EvaporationRecord:
    __slots__ = ("number", "node_id", "start", "stop", "extra")

    def __init__(self, number, node_id, start, stop, extra):
        self.number = number
        self.node_id = node_id
        self.start = start   # (3,) м — где сидел атом
        self.stop = stop     # (3,) м — где остановился (детектор)
        self.extra = extra   # хвост строки как есть (tof, probability, ...)


def run_tapsim(tapsim_bin, mesh_cfg, mesh_txt, event_limit, workdir, log_path,
               init_event_limit=None):
    cmd = [tapsim_bin, "evaporation", str(mesh_cfg), str(mesh_txt),
           f"--event-limit={int(event_limit)}", "--write-ascii"]
    if init_event_limit is not None:
        cmd.append(f"--init-event-limit={int(init_event_limit)}")
    with open(log_path, "w") as log:
        subprocess.run(cmd, cwd=str(workdir), stdout=log,
                       stderr=subprocess.STDOUT, check=True)


def parse_results(workdir):
    """Прочитать все results_data.* из каталога шага."""
    records = []
    for path in sorted(glob.glob(os.path.join(str(workdir), "results_data*"))):
        with open(path) as f:
            in_body = False
            for line in f:
                stripped = line.strip()
                if not in_body:
                    if stripped.startswith("ASCII"):
                        in_body = True
                    continue
                if not stripped or stripped.startswith("#"):
                    continue
                cols = stripped.split()
                if len(cols) < 10:
                    continue
                records.append(EvaporationRecord(
                    number=int(cols[2]),
                    node_id=int(cols[1]),
                    start=np.array([float(cols[4]), float(cols[5]),
                                    float(cols[6])]),
                    stop=np.array([float(cols[7]), float(cols[8]),
                                   float(cols[9])]),
                    extra=cols[10:],
                ))
    return records


def mark_evaporated(node_file, records, log, tol=1e-12):
    """Испарённые узлы -> вакуум (ID 0). Порядок и номера узлов не меняются.

    Возвращает список индексов испарённых узлов.
    """
    if not records:
        return []
    by_number = node_file.index_by_number()
    evaporated = []
    unmatched = []
    for rec in records:
        idx = by_number.get(rec.number)
        if idx is not None:
            d = float(np.linalg.norm(node_file.coords[idx] - rec.start))
            if d < tol:
                evaporated.append(idx)
                continue
            log.warning(
                "узел number=%d: координаты results (%s) не совпали с сеткой "
                "(расхождение %.3e м) — сопоставляю по координатам",
                rec.number, rec.start, d)
        unmatched.append(rec)

    if unmatched:
        atom_idx = np.flatnonzero(node_file.atom_mask)
        starts = np.stack([r.start for r in unmatched])
        local, dist = match_points(node_file.coords[atom_idx], starts)
        for r, li, d in zip(unmatched, local, dist):
            if d > 1e-11:  # 0.1 A — уже подозрительно
                raise RuntimeError(
                    f"Не удалось сопоставить испарённый атом number={r.number} "
                    f"start={r.start}: ближайший узел в {d:.3e} м")
            evaporated.append(int(atom_idx[li]))

    evaporated = sorted(set(evaporated))
    node_file.ids[evaporated] = 0
    return evaporated
