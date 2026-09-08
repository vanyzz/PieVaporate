"""Релаксация подвижной зоны эмиттера в LAMMPS.

В расчёт передаётся только подвижная зона плюс замороженный буфер
шириной `buffer` (больше cutoff MEAM ~4.8 A). Заморозка сделана через
отдельные типы атомов (mobile 1..E, frozen E+1..2E) и fix setforce.
Термическая МД — опциональная стадия перед минимизацией.
"""

import os
import re
import subprocess

import numpy as np

from vaporate.neighbors import within_distance_of

M2A = 1e10  # метры -> ангстремы


def select_mobile(coords_a, cn, cfg_mobile):
    """Маска подвижных атомов. coords_a — координаты атомов в ангстремах."""
    mode = cfg_mobile["mode"]
    z = coords_a[:, 2]
    apex_z = z.max()
    surface = cn < int(cfg_mobile["cn_bulk"])
    if mode == "all":
        return np.ones(len(coords_a), dtype=bool)
    if mode == "surface":
        return surface
    if mode == "apex":
        return z > apex_z - float(cfg_mobile["apex_depth"])
    if mode == "top_fraction":
        frac = float(cfg_mobile["top_fraction"])
        n_top = max(1, int(round(frac * len(coords_a))))
        threshold = np.partition(z, len(z) - n_top)[len(z) - n_top]
        return z >= threshold
    if mode == "surface_apex":
        return surface & (z > apex_z - float(cfg_mobile["apex_depth"]))
    raise ValueError(f"Неизвестный режим mobile.mode: {mode}")


def build_subset(coords_a, mobile_mask, buffer_a):
    """Индексы атомов, которые поедут в LAMMPS: подвижные + буфер."""
    near = within_distance_of(coords_a, coords_a[mobile_mask], buffer_a)
    subset_mask = near | mobile_mask
    return np.flatnonzero(subset_mask)


def write_data_file(path, coords_a, type_ids, masses):
    """LAMMPS data file, atom_style atomic. coords_a в ангстремах."""
    lo = coords_a.min(axis=0) - 15.0
    hi = coords_a.max(axis=0) + 15.0
    with open(path, "w") as f:
        f.write("LAMMPS data file (vaporate)\n\n")
        f.write(f"{len(coords_a)} atoms\n")
        f.write(f"{len(masses)} atom types\n\n")
        f.write(f"{lo[0]:.6f} {hi[0]:.6f} xlo xhi\n")
        f.write(f"{lo[1]:.6f} {hi[1]:.6f} ylo yhi\n")
        f.write(f"{lo[2]:.6f} {hi[2]:.6f} zlo zhi\n\n")
        f.write("Masses\n\n")
        for t, m in enumerate(masses, start=1):
            f.write(f"{t} {m}\n")
        f.write("\nAtoms # atomic\n\n")
        for i in range(len(coords_a)):
            f.write(f"{i + 1} {type_ids[i]} "
                    f"{coords_a[i, 0]:.10f} {coords_a[i, 1]:.10f} "
                    f"{coords_a[i, 2]:.10f}\n")


def write_input_file(path, cfg_lammps, elements, has_frozen):
    """in.relax: метал-единицы, meam, заморозка, опц. МД, минимизация."""
    lib = cfg_lammps["library_meam"]
    par = cfg_lammps["element_meam"]
    if not par or par.lower() == "none":
        par = "NULL"
    n_el = len(elements)
    lib_elements = " ".join(elements)
    # типы 1..E — подвижные, E+1..2E — замороженные, все указывают на элементы
    type_map = " ".join(elements + (elements if has_frozen else []))
    mobile_types = " ".join(str(t) for t in range(1, n_el + 1))
    mn = cfg_lammps["minimize"]
    md = cfg_lammps["md"]

    lines = [
        "# vaporate: релаксация подвижной зоны эмиттера",
        "units metal",
        "atom_style atomic",
        "boundary f f f",       # строго ДО read_data
        "",
        "read_data data.emitter",
        "",
        "pair_style meam",
        f"pair_coeff * * {lib} {lib_elements} {par} {type_map}",
        "",
        "neighbor 1.0 bin",
        "neigh_modify every 1 delay 0 check yes",
        "",
        f"group mobile type {mobile_types}",
    ]
    if has_frozen:
        lines += [
            "group frozen subtract all mobile",
            "fix hold frozen setforce 0.0 0.0 0.0",
        ]
    lines += ["", "thermo 25", "thermo_style custom step pe fnorm fmax", ""]

    if int(md["steps"]) > 0 and float(md["temperature"]) > 0:
        temp = float(md["temperature"])
        lines += [
            f"timestep {float(md['timestep'])}",
            f"velocity mobile create {temp} 4928459 dist gaussian",
            f"fix integ mobile nvt temp {temp} {temp} "
            f"{100 * float(md['timestep'])}",
            f"run {int(md['steps'])}",
            "unfix integ",
            "velocity all set 0.0 0.0 0.0",
            "",
        ]

    lines += [
        f"min_style {mn['style']}",
        f"minimize {mn['etol']} {mn['ftol']} {int(mn['maxiter'])} "
        f"{int(mn['maxeval'])}",
        "",
        "write_dump all custom relaxed.dump id type x y z "
        "modify sort id format float %20.15g",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def run_lammps(cfg_lammps, workdir, log_name="log.lammps"):
    cmd = []
    prefix = str(cfg_lammps.get("cmd_prefix") or "").strip()
    if prefix:
        cmd += prefix.split()
    cmd += [cfg_lammps["bin"], "-l", log_name, "-i", "in.relax"]
    try:
        subprocess.run(cmd, cwd=str(workdir), check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as exc:
        tail = ""
        log_path = os.path.join(str(workdir), log_name)
        if os.path.exists(log_path):
            with open(log_path) as f:
                tail = "".join(f.readlines()[-25:])
        raise RuntimeError(f"LAMMPS завершился с ошибкой.\n"
                           f"Хвост {log_name}:\n{tail}") from exc


def read_dump(path):
    """Прочитать relaxed.dump -> координаты (A), отсортированные по id."""
    ids, coords = [], []
    with open(path) as f:
        lines = f.readlines()
    i = 0
    col_names = None
    while i < len(lines):
        if lines[i].startswith("ITEM: ATOMS"):
            col_names = lines[i].split()[2:]
            i += 1
            break
        i += 1
    if col_names is None:
        raise RuntimeError(f"{path}: не найден блок ITEM: ATOMS")
    ci = {name: k for k, name in enumerate(col_names)}
    for line in lines[i:]:
        cols = line.split()
        if len(cols) < len(col_names):
            continue
        ids.append(int(cols[ci["id"]]))
        coords.append((float(cols[ci["x"]]), float(cols[ci["y"]]),
                       float(cols[ci["z"]])))
    order = np.argsort(ids)
    return np.asarray(coords, dtype=np.float64)[order]


def check_convergence(log_path, ftol, log):
    """Разобрать итог минимизации, честно предупредить о несходимости."""
    text = open(log_path).read()
    crit = re.search(r"Stopping criterion\s*=\s*(.+)", text)
    fnorm = re.findall(r"Force two-norm initial, final\s*=\s*([\d.eE+-]+)\s+"
                       r"([\d.eE+-]+)", text)
    criterion = crit.group(1).strip() if crit else "?"
    final = float(fnorm[-1][1]) if fnorm else float("nan")
    log.info("минимизация: критерий остановки '%s', |F| финальная = %.3e эВ/A",
             criterion, final)
    if "linesearch" in criterion.lower():
        log.warning("остановка по linesearch — проверьте геометрию: слишком "
                    "близкие атомы, потенциал; увеличение maxiter НЕ поможет")
    elif "max iterations" in criterion.lower():
        log.warning("достигнут maxiter — увеличьте lammps.minimize.maxiter")
    return criterion, final


def relax(node_file, cn_atoms, cfg, id_of_symbol, workdir, log):
    """Полный цикл LAMMPS-релаксации. Обновляет node_file.coords in place.

    Возвращает (n_mobile, n_subset, max_смещение_в_A) или None, если
    подвижная зона пуста.
    """
    lcfg = cfg["lammps"]
    elements = list(id_of_symbol)
    atom_idx = np.flatnonzero(node_file.atom_mask)
    coords_a = node_file.coords[atom_idx] * M2A

    mobile = select_mobile(coords_a, cn_atoms, lcfg["mobile"])
    if not mobile.any():
        log.warning("подвижная зона пуста — LAMMPS пропущен")
        return None
    subset_local = build_subset(coords_a, mobile, float(lcfg["buffer"]))
    subset_nodes = atom_idx[subset_local]
    sub_coords = coords_a[subset_local]
    sub_mobile = mobile[subset_local]

    # тип: индекс элемента (1..E) для подвижных, E+1..2E для замороженных
    n_el = len(elements)
    el_of_base = {base: k for k, (el, base) in enumerate(id_of_symbol.items())}
    base_ids = (node_file.ids[subset_nodes] // 10) * 10
    el_index = np.array([el_of_base[int(b)] for b in base_ids])
    type_ids = el_index + 1
    has_frozen = bool((~sub_mobile).any())
    type_ids = np.where(sub_mobile, type_ids, type_ids + n_el)

    masses = [cfg["emitter"]["elements"][el]["mass"] for el in elements]
    if has_frozen:
        masses = masses + masses

    write_data_file(workdir / "data.emitter", sub_coords, type_ids, masses)
    write_input_file(workdir / "in.relax", lcfg, elements, has_frozen)
    run_lammps(lcfg, workdir)
    check_convergence(workdir / "log.lammps", lcfg["minimize"]["ftol"], log)

    new_coords = read_dump(workdir / "relaxed.dump")
    if len(new_coords) != len(sub_coords):
        raise RuntimeError(
            f"LAMMPS вернул {len(new_coords)} атомов вместо {len(sub_coords)} "
            f"— атомы потеряны (boundary f f f их не удаляет; проверьте лог)")

    disp = np.linalg.norm(new_coords - sub_coords, axis=1)
    frozen_disp = disp[~sub_mobile].max() if has_frozen else 0.0
    if frozen_disp > 1e-6:
        raise RuntimeError(f"Замороженные атомы сместились на {frozen_disp:.2e}"
                           " A — нарушение заморозки, что-то не так с input")
    log.info("LAMMPS: подвижных %d, всего в расчёте %d, "
             "макс. смещение %.3f A", int(sub_mobile.sum()),
             len(sub_coords), float(disp.max()))

    node_file.coords[subset_nodes] = new_coords / M2A
    return int(sub_mobile.sum()), len(sub_coords), float(disp.max())
