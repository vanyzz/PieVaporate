"""meshgen (один раз на весь прогон) и генерация mesh.cfg.

mesh.cfg содержит по 10 записей на элемент: ID = base+CN (10..19 для
первого элемента), каждая со своим EVAPORATION_FIELD_STRENGTH из
e_fields[CN] — это механизм "site-specific evaporation fields" pyvaporate.
"""

import os
import subprocess

# INPUT_PLC_RECOVERY_HEIGHT — шаг по z (в МЕТРАХ) слоёв PLC-оболочки вокруг
# образца. Захардкоженный в pyvaporate 1e-8 м рассчитан на кончики в десятки
# нм; для маленького эмиттера этот шаг больше самого образца, оболочка
# вырождается и tetgen падает с SIGSEGV. Поэтому подставляем его из
# фактической высоты эмиттера (~10 слоёв), с потолком 1e-8 (старое поведение
# для больших эмиттеров).
MESHGEN_INI = """LEVEL_LIMIT = 0

RESULTS_CHUNK_SIZE = 0
RESULTS_FILENAME = **FILENAME HERE**

INPUT_XY_EXPANSION = 1.5
INPUT_Z_EXPANSION = 1.1
INPUT_PLC_CONTOUR_RADIUS = 100
INPUT_PLC_CONTOUR_PHI = 16
INPUT_PLC_CONTOUR_HEIGHT = 100
INPUT_PLC_RECOVERY_RADIUS = 50
INPUT_PLC_RECOVERY_PHI = 32
INPUT_PLC_RECOVERY_HEIGHT = {recovery_height:.5e}
INPUT_CYLINDER_XY_EXPANSION = 7.5
INPUT_CYLINDER_Z_EXPANSION = 7.5
INPUT_CYLINDER_RESOLUTION = 32

FIRST_LEVEL_TETGEN_PARAMS = zpqQa
FIRST_LEVEL_VOLUME_CONSTRAINTS = 1.33333e-27

SECOND_LEVEL_TETGEN_PARAMS = zpqQ
SECOND_LEVEL_MAXIMUM_CONSTRAINTS = 1.79769e+308

THIRD_LEVEL_CYLINDER_RADIUS = 4e-06
THIRD_LEVEL_CYLINDER_HEIGHT = 1e-06
THIRD_LEVEL_INNER_CYLINDER_RESOLUTION = 64
THIRD_LEVEL_OUTWARD_CYLINDER_RESOLUTION = 64
THIRD_LEVEL_MAXIMUM_CONSTRAINTS = 1.79769e+308

FOURTH_LEVEL_CYLINDER_RADIUS = 0.4
FOURTH_LEVEL_CYLINDER_HEIGHT = 0.1
FOURTH_LEVEL_INNER_CYLINDER_RESOLUTION = 32
FOURTH_LEVEL_OUTWARD_CYLINDER_RESOLUTION = 512
FOURTH_LEVEL_MAXIMUM_CONSTRAINTS = 1.66667e-07

MINIMUM_VOLUME = 2.08333e-27
VOLUME_DECAY_EXPONENT = 3

DISTANCE_MEASURE_RADIUS_RESOLUTION = 1000
DISTANCE_MEASURE_THETA_RESOLUTION = 32
DISTANCE_MEASURE_PHI_RESOLUTION = 64

MAXIMUM_REFINE_CYCLES = 15
REFINE_THRESHOLD = 0

MAXIMUM_EDGE_FILTER_CYCLES = 15
EDGE_FILTER_LENGTH = 5e-10

VACUUM_MARKER = 0
TOP_MARKER = 1
BOTTOM_MARKER = 2
SIDES_MARKER = 3

ASCII_OUTPUT_MODE = 0
"""

_CFG_BOUNDARY_BLOCKS = """ASCII

TEMPERATURE = {temperature:.5e}

ID = 0
NAME = Vacuum
CHARGE_DENSITY = 0.00000e+00
DIELECTRICITY = 1.00000e+00
REMOVABLE = 0
NEUMANN_BOUNDARY = 0
DIRICHLET_BOUNDARY = 0
POTENTIAL = 0.00000e+00
MASS = 0.00000e+00
EVAPORATION_CHARGE_STATE = 0
EVAPORATION_FIELD_STRENGTH = 0.00000e+00
EVAPORATION_ACTIVATION_ENERGY = 0.00000e+00

ID = 1
NAME = Top
CHARGE_DENSITY = 0.00000e+00
DIELECTRICITY = 1.00000e+00
REMOVABLE = 0
NEUMANN_BOUNDARY = 0
DIRICHLET_BOUNDARY = 1
POTENTIAL = 0.00000e+00
MASS = 0.00000e+00
EVAPORATION_CHARGE_STATE = 0
EVAPORATION_FIELD_STRENGTH = 0.00000e+00
EVAPORATION_ACTIVATION_ENERGY = 0.00000e+00

ID = 2
NAME = Bottom
CHARGE_DENSITY = 0.00000e+00
DIELECTRICITY = 1.00000e+00
REMOVABLE = 0
NEUMANN_BOUNDARY = 1
DIRICHLET_BOUNDARY = 0
POTENTIAL = {voltage:.5e}
MASS = 0.00000e+00
EVAPORATION_CHARGE_STATE = 0
EVAPORATION_FIELD_STRENGTH = 0.00000e+00
EVAPORATION_ACTIVATION_ENERGY = 0.00000e+00

ID = 3
NAME = Sides
CHARGE_DENSITY = 0.00000e+00
DIELECTRICITY = 1.00000e+00
REMOVABLE = 0
NEUMANN_BOUNDARY = 0
DIRICHLET_BOUNDARY = 1
POTENTIAL = 0.00000e+00
MASS = 0.00000e+00
EVAPORATION_CHARGE_STATE = 0
EVAPORATION_FIELD_STRENGTH = 0.00000e+00
EVAPORATION_ACTIVATION_ENERGY = 0.00000e+00
"""

_CFG_ATOM_BLOCK = """
ID = {node_id}
NAME = {name}
CHARGE_DENSITY = 0.00000e+00
DIELECTRICITY = 1.00000e+00
REMOVABLE = 1
NEUMANN_BOUNDARY = 0
DIRICHLET_BOUNDARY = 1
POTENTIAL = {voltage:.5e}
MASS = {mass}
EVAPORATION_CHARGE_STATE = {charge}
EVAPORATION_FIELD_STRENGTH = {field:.5e}
EVAPORATION_ACTIVATION_ENERGY = {activation:.5e}
"""


def recovery_height_for(z_extent_m):
    """Шаг слоёв PLC: ~1/10 высоты эмиттера, не крупнее старого 1e-8 м."""
    return float(min(1e-8, max(2e-10, z_extent_m / 10.0)))


def write_meshgen_ini(path, recovery_height=1e-8):
    with open(path, "w") as f:
        f.write(MESHGEN_INI.format(recovery_height=recovery_height))


def write_mesh_cfg(path, cfg, id_of_symbol):
    ev = cfg["evaporation"]
    parts = [_CFG_BOUNDARY_BLOCKS.format(
        temperature=float(ev["temperature"]), voltage=float(ev["voltage"]))]
    for element, base_id in id_of_symbol.items():
        spec = cfg["emitter"]["elements"][element]
        for cn in range(10):
            field = spec["e_fields"].get(cn, spec["e_fields"][max(spec["e_fields"])])
            parts.append(_CFG_ATOM_BLOCK.format(
                node_id=base_id + cn,
                name=f"{element}_{cn}",
                voltage=float(ev["voltage"]),
                mass=spec["mass"],
                charge=spec["charge"],
                field=float(field),
                activation=float(ev["activation_energy"]),
            ))
    with open(path, "w") as f:
        f.write("".join(parts))


def run_meshgen(meshgen_bin, emitter_path, mesh_path, workdir, log_path,
                recovery_height=1e-8):
    """Запустить meshgen ОДИН раз (шаг 0). Дальше сетка не перестраивается."""
    write_meshgen_ini(workdir / "meshgen.ini", recovery_height)
    cmd = [meshgen_bin, str(emitter_path), str(mesh_path),
           "--create-config-template=mesh.cfg.template", "--write-ascii"]
    with open(log_path, "w") as log:
        result = subprocess.run(cmd, cwd=str(workdir), stdout=log,
                                stderr=subprocess.STDOUT)
    if result.returncode != 0:
        tail = ""
        if os.path.exists(log_path):
            lines = [l for l in open(log_path).read().splitlines()
                     if l.strip() and l.strip() != "0"]  # отладочные нули форка
            tail = "\n".join(lines[-15:])
        raise RuntimeError(
            f"meshgen завершился с кодом {result.returncode} "
            f"(сигнал {-result.returncode if result.returncode < 0 else '-'}).\n"
            f"recovery_height был {recovery_height:.3e} м.\n"
            f"Хвост meshgen.log (без отладочных нулей):\n{tail}")
