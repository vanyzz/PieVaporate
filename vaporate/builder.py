"""Построение эмиттера из кристаллической решётки.

Геометрия (размеры в ангстремах, в файл пишутся метры):
  - цилиндр радиуса `radius` высотой `side_height`, сверху полусфера
    того же радиуса -> атомы (id 10, 20, ...);
  - вокруг, до радиуса radius+vacuum_radius, узлы решётки -> вакуум (id 0);
  - нижняя плоскость z=0 -> дно (id 2).

Решётка строится с физической постоянной, масштабирование координат
на интерфейсе TAPSim <-> LAMMPS не требуется.
"""

import math

import numpy as np

from vaporate.nodefile import NodeFile


def _orient_axes(z_axis, x_axis, y_axis):
    z = np.asarray(z_axis, dtype=float)
    if isinstance(x_axis, str) and x_axis == "auto":
        probe = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(z / np.linalg.norm(z), probe)) > 0.99:
            probe = np.array([0.0, 1.0, 0.0])
        x = np.cross(z, probe)
    else:
        x = np.asarray(x_axis, dtype=float)
    if isinstance(y_axis, str) and y_axis == "auto":
        y = np.cross(z, x)
    else:
        y = np.asarray(y_axis, dtype=float)

    def as_int_dir(v):
        return [int(round(c)) for c in np.asarray(v, dtype=float)]

    return as_int_dir(x), as_int_dir(y), as_int_dir(z)


def _ase_lattice(element, basis, directions, size, lattice_constant):
    from ase.lattice.cubic import (BodyCenteredCubic, FaceCenteredCubic,
                                   SimpleCubic)
    builders = {"bcc": BodyCenteredCubic, "fcc": FaceCenteredCubic,
                "sc": SimpleCubic}
    builder = builders.get(basis.lower())
    if builder is None:
        raise ValueError(f"Неизвестный базис: {basis} (BCC/FCC/SC)")
    kwargs = dict(size=size, directions=directions, symbol=element)
    if lattice_constant:
        kwargs["latticeconstant"] = float(lattice_constant)
    return builder(**kwargs)


def _carve(points, symbols, id_of_symbol, radius, side_height, vacuum_radius,
           rng):
    """Разметить точки решётки на атомы/вакуум/дно. points в ангстремах."""
    R = radius + vacuum_radius
    cx = points[:, 0].mean()
    cy = points[:, 1].mean()
    z0 = points[:, 2].min()
    x = points[:, 0] - cx
    y = points[:, 1] - cy
    z = points[:, 2] - z0
    r2_xy = x * x + y * y
    r2_cap = r2_xy + (z - side_height) ** 2

    in_big = ((z < side_height) & (r2_xy < R * R)) | (r2_cap < R * R)
    is_bottom = (z < 1e-5) & (r2_xy < R * R)
    is_atom = (~is_bottom) & (((z < side_height) & (r2_xy < radius * radius))
                              | (r2_cap < radius * radius))
    is_vacuum = in_big & (~is_bottom) & (~is_atom)

    keep = is_bottom | is_atom | is_vacuum
    coords = np.column_stack([x, y, z])[keep] * 1e-10  # ангстремы -> метры
    bottom_k = is_bottom[keep]
    atom_k = is_atom[keep]

    ids = np.zeros(keep.sum(), dtype=np.int64)          # вакуум по умолчанию
    ids[bottom_k] = 2
    kept_symbols = np.asarray(symbols)[keep]
    for sym, base_id in id_of_symbol.items():
        ids[atom_k & (kept_symbols == sym)] = base_id
    return coords, ids


def _apply_alloy(ids, id_of_symbol, elements_cfg, rng):
    """Случайное замещение основного элемента примесями по fract_occ."""
    names = list(elements_cfg)
    if len(names) < 2:
        return ids
    host_id = id_of_symbol[names[0]]
    host_idx = np.flatnonzero(ids == host_id)
    n_host = len(host_idx)
    taken = np.zeros(n_host, dtype=bool)
    for el in names[1:]:
        frac = float(elements_cfg[el].get("fract_occ", 0.0))
        n_sub = int(math.floor(frac * n_host))
        free = np.flatnonzero(~taken)
        pick = rng.choice(free, size=min(n_sub, len(free)), replace=False)
        taken[pick] = True
        ids[host_idx[pick]] = id_of_symbol[el]
    return ids


def build_emitter(cfg, id_of_symbol):
    """Построить NodeFile эмиттера по конфигу (source: с нуля или из uc_file)."""
    em = cfg["emitter"]
    rng = np.random.default_rng(cfg.get("random_seed", 42))
    radius = float(em["radius"])
    side_height = float(em["side_height"])
    vacuum_radius = float(em["vacuum_radius"])
    R = radius + vacuum_radius

    x_axis, y_axis, z_axis = _orient_axes(
        em["orientation"]["z"], em["orientation"]["x"], em["orientation"]["y"])

    if em["source"]["uc_file"] != "none":
        from ase.build import make_supercell
        from ase.io import read as ase_read
        atoms = ase_read(em["source"]["uc_file"])
        pts = atoms.get_positions()
        rep = (
            int(math.ceil(2 * R / pts[:, 0].max())) + 1,
            int(math.ceil(2 * R / pts[:, 1].max())) + 1,
            int(math.ceil((side_height + R) / pts[:, 2].max())) + 1,
        )
        atoms = make_supercell(atoms, np.diag(rep))
        points = atoms.get_positions()
        symbols = atoms.get_chemical_symbols()
    else:
        element = list(em["elements"])[0]
        probe = _ase_lattice(element, em["basis"], [x_axis, y_axis, z_axis],
                             (1, 1, 1), em["lattice_constant"])
        pts = probe.get_positions()
        size = (
            int(math.ceil(2 * R / pts[:, 0].max())) + 1,
            int(math.ceil(2 * R / pts[:, 1].max())) + 1,
            int(math.ceil((side_height + R) / pts[:, 2].max())) + 1,
        )
        lattice = _ase_lattice(element, em["basis"], [x_axis, y_axis, z_axis],
                               size, em["lattice_constant"])
        points = lattice.get_positions()
        symbols = lattice.get_chemical_symbols()

    coords, ids = _carve(points, symbols, id_of_symbol, radius, side_height,
                         vacuum_radius, rng)
    ids = _apply_alloy(ids, id_of_symbol, em["elements"], rng)

    comments = ["# " + " ".join(f"{v}={k}" for k, v in id_of_symbol.items())]
    node_file = NodeFile(coords, ids, comments=comments)
    node_file.ensure_numbers()
    return node_file


def scale_node_file(path_in, path_out, factor):
    """Одноразовое ГЛОБАЛЬНОЕ масштабирование готового node-файла.

    Используйте, чтобы привести старый эмиттер с a=5.0 A к физической
    решётке (factor = 3.165/5.0). Масштабируются ВСЕ узлы, включая
    вакуум и дно, поэтому геометрия остаётся самоподобной и никакого
    масштабирования дальше по пайплайну не требуется.
    """
    nf = NodeFile.read(path_in)
    nf.coords *= float(factor)
    nf.write(path_out, with_numbers=nf.numbers is not None,
             with_potentials=nf.potentials is not None)
    return nf
