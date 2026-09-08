"""Оркестрация всего цикла: meshgen (один раз) -> [tapsim -> LAMMPS]*N."""

import csv
import glob
import json
import logging
import os
from pathlib import Path

import numpy as np
import yaml

from vaporate import builder, lammps, meshgen, tapsim
from vaporate.config import element_base_ids, resolve_events
from vaporate.neighbors import coordination_numbers
from vaporate.nodefile import NodeFile

M2A = 1e10


def _setup_logging(workdir):
    log = logging.getLogger("vaporate")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s",
                            datefmt="%H:%M:%S")
    for handler in (logging.StreamHandler(),
                    logging.FileHandler(workdir / "vaporate.log")):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    return log


class Pipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        self.workdir = Path(cfg["workdir"])
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.log = _setup_logging(self.workdir)
        self.id_of_symbol = element_base_ids(cfg)
        self.mesh = None          # текущий NodeFile (mesh с FEM-узлами)
        self.stats = []

    def _cn_atoms(self):
        """Координационные числа атомов (cutoff из конфига, в ангстремах)."""
        atom_idx = np.flatnonzero(self.mesh.atom_mask)
        coords_a = self.mesh.coords[atom_idx] * M2A
        cn = coordination_numbers(coords_a, float(self.cfg["lammps"]["cn_cutoff"]))
        return atom_idx, cn

    def _assign_ids_by_cn(self, atom_idx, cn):
        """ID = base + min(CN, 9); атомы с CN == 0 считаются оторвавшимися."""
        lost = atom_idx[cn == 0]
        keep = cn > 0
        base = (self.mesh.ids[atom_idx] // 10) * 10
        self.mesh.ids[atom_idx[keep]] = base[keep] + np.minimum(cn[keep], 9)
        if len(lost):
            self.mesh.ids[lost] = 0
            self.log.info("оторвавшихся атомов (CN=0) переведено в вакуум: %d",
                          len(lost))
        return len(lost)

    def step0(self):
        """Эмиттер -> meshgen (единственный запуск) -> начальная разметка."""
        cfg = self.cfg
        d0 = self.workdir / "step_000"
        d0.mkdir(exist_ok=True)
        emitter_path = d0 / "emitter.txt"

        source = cfg["emitter"]["source"]
        if source["node_file"] != "none":
            self.log.info("импорт эмиттера из %s", source["node_file"])
            emitter = NodeFile.read(source["node_file"])
        else:
            self.log.info("построение эмиттера с нуля (%s, a=%s)",
                          cfg["emitter"]["basis"],
                          cfg["emitter"]["lattice_constant"] or "ASE default")
            emitter = builder.build_emitter(cfg, self.id_of_symbol)
        # meshgen надёжно читает 4-колоночный файл с флагами 0 0
        emitter.write(emitter_path, with_numbers=False, with_potentials=False)
        self.log.info("эмиттер: %d узлов, из них атомов %d",
                      emitter.n_nodes, emitter.n_atoms)

        z_extent = float(emitter.coords[:, 2].max() - emitter.coords[:, 2].min())
        rec_h = meshgen.recovery_height_for(z_extent)
        self.log.info("meshgen (единственный запуск за весь прогон); "
                      "высота эмиттера %.2e м, PLC recovery height %.2e м",
                      z_extent, rec_h)
        meshgen.run_meshgen(cfg["evaporation"]["meshgen_bin"], emitter_path,
                            d0 / "mesh.txt", d0, d0 / "meshgen.log",
                            recovery_height=rec_h)
        self.mesh = NodeFile.read(d0 / "mesh.txt")
        self.mesh.ensure_numbers()
        self.log.info("mesh: %d узлов (включая FEM-вакуум), атомов %d",
                      self.mesh.n_nodes, self.mesh.n_atoms)

        meshgen.write_mesh_cfg(d0 / "mesh.cfg", cfg, self.id_of_symbol)
        self.mesh_cfg_path = (d0 / "mesh.cfg").resolve()

        atom_idx, cn = self._cn_atoms()
        bulk_cn = int(np.percentile(cn, 90))
        self.log.info("начальные CN: медиана %d, 90-й перцентиль %d",
                      int(np.median(cn)), bulk_cn)
        if bulk_cn == 0:
            raise RuntimeError(
                "Все координационные числа нулевые: постоянная решётки не "
                "согласована с cn_cutoff (это симптом нефизичной решётки, "
                "например a=5.0 A для W). Пересоберите эмиттер с физическим "
                "a или используйте 'vaporate scale-emitter'.")

        if cfg["lammps"]["enabled"]:
            self.log.info("начальная релаксация поверхности...")
            lammps.relax(self.mesh, cn, cfg, self.id_of_symbol, d0, self.log)
            atom_idx, cn = self._cn_atoms()
        self._assign_ids_by_cn(atom_idx, cn)

        self.mesh.write(d0 / "mesh.txt", with_numbers=True)
        self.n_atoms_initial = self.mesh.n_atoms
        with open(self.workdir / "config_used.yaml", "w") as f:
            yaml.safe_dump(self.cfg, f, allow_unicode=True, sort_keys=False)
        self._save_state(0)
        return d0

    def step(self, number):
        cfg = self.cfg
        d = self.workdir / f"step_{number:03d}"
        d.mkdir(exist_ok=True)
        for old in glob.glob(str(d / "results_data*")):
            os.remove(old)

        mesh_path = d / "mesh.txt"
        self.mesh.write(mesh_path, with_numbers=True)

        events = self.events_per_step
        self.log.info("STEP %d: tapsim evaporation, событий: %d ...",
                      number, events)
        tapsim.run_tapsim(cfg["evaporation"]["tapsim_bin"], self.mesh_cfg_path,
                          mesh_path, events, d, d / "tapsim.log",
                          cfg["evaporation"]["init_event_limit"])

        records = tapsim.parse_results(d)
        evaporated = tapsim.mark_evaporated(self.mesh, records, self.log)
        self.log.info("испарено атомов: %d (записей в results: %d)",
                      len(evaporated), len(records))
        if not evaporated:
            self.log.warning("TAPSim не испарил ни одного атома — проверьте "
                             "tapsim.log, поля испарения и потенциал")

        atom_idx, cn = self._cn_atoms()
        relax_info = None
        if cfg["lammps"]["enabled"]:
            relax_info = lammps.relax(self.mesh, cn, cfg, self.id_of_symbol,
                                      d, self.log)
            atom_idx, cn = self._cn_atoms()
        n_lost = self._assign_ids_by_cn(atom_idx, cn)

        self.mesh.write(d / "mesh_out.txt", with_numbers=True)
        self.stats.append({
            "step": number,
            "evaporated": len(evaporated),
            "lost_cn0": n_lost,
            "atoms_left": self.mesh.n_atoms,
            "mobile": relax_info[0] if relax_info else 0,
            "in_lammps": relax_info[1] if relax_info else 0,
            "max_disp_A": round(relax_info[2], 4) if relax_info else 0.0,
        })
        self._write_stats()

        if cfg["cleanup"]:
            for pattern in ("trajectory_data*", "dump*", "geometry.dat",
                            "grid_data*"):
                for f in glob.glob(str(d / pattern)):
                    os.remove(f)

    def _write_stats(self):
        path = self.workdir / "run_stats.csv"
        if not self.stats:
            return
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.stats[0]))
            writer.writeheader()
            writer.writerows(self.stats)

    def _save_state(self, completed_step):
        state = {"n_atoms_initial": int(self.n_atoms_initial),
                 "completed_step": int(completed_step)}
        with open(self.workdir / "state.json", "w") as f:
            json.dump(state, f)

    def _try_resume(self):
        """Восстановить состояние после падения/остановки.

        Возвращает номер последнего ЗАВЕРШЁННОГО шага или None, если
        возобновлять нечего. Незавершённый шаг (без mesh_out.txt)
        переделывается заново.
        """
        state_path = self.workdir / "state.json"
        if not state_path.exists():
            return None
        with open(state_path) as f:
            state = json.load(f)
        completed = int(state["completed_step"])
        mesh_file = (self.workdir / "step_000" / "mesh.txt" if completed == 0
                     else self.workdir / f"step_{completed:03d}" / "mesh_out.txt")
        cfg_file = self.workdir / "step_000" / "mesh.cfg"
        if not mesh_file.exists() or not cfg_file.exists():
            raise RuntimeError(
                f"state.json говорит о завершённом шаге {completed}, но "
                f"{mesh_file if not mesh_file.exists() else cfg_file} "
                f"отсутствует. Либо восстановите файл, либо начните заново: "
                f"python3 -m vaporate run setup.yaml --restart")
        self.mesh = NodeFile.read(mesh_file)
        self.mesh.ensure_numbers()
        self.mesh_cfg_path = cfg_file.resolve()
        self.n_atoms_initial = int(state["n_atoms_initial"])
        stats_path = self.workdir / "run_stats.csv"
        if stats_path.exists():
            with open(stats_path, newline="") as f:
                self.stats = [row for row in csv.DictReader(f)
                              if int(row["step"]) <= completed]
        self.log.info(
            "ВОЗОБНОВЛЕНИЕ: найден завершённый шаг %d (%d атомов в сетке); "
            "meshgen и предыдущие шаги не пересчитываются. Параметры эмиттера "
            "в setup.yaml на возобновление не влияют.",
            completed, self.mesh.n_atoms)
        return completed

    def run(self, restart=False):
        if restart and (self.workdir / "state.json").exists():
            os.remove(self.workdir / "state.json")
            self.log.info("--restart: state.json удалён, начинаю заново "
                          "(старые step_* каталоги будут перезаписаны)")
        completed = self._try_resume()
        if completed is None:
            self.step0()
            completed = 0
        ev = self.cfg["evaporation"]
        total = resolve_events(ev["total_events"], self.n_atoms_initial)
        self.events_per_step = resolve_events(ev["events_per_step"],
                                              self.n_atoms_initial)
        n_steps = total // self.events_per_step
        if completed >= n_steps:
            self.log.info("все %d шагов уже завершены; чтобы продолжить "
                          "испарение, увеличьте total_events в setup.yaml "
                          "и запустите снова", n_steps)
            return
        self.log.info("план: %d атомов всего, %d за шаг -> %d шагов "
                      "(начинаю с шага %d)",
                      total, self.events_per_step, n_steps, completed + 1)
        for number in range(completed + 1, n_steps + 1):
            self.step(number)
            self._save_state(number)
        self.mesh.write(self.workdir / "final_mesh.txt", with_numbers=True)
        self.log.info("Готово. Статистика: %s", self.workdir / "run_stats.csv")
