"""Конфигурация: значения по умолчанию + слияние с setup.yaml."""

import copy
import os

import yaml

# Поля испарения по координационному числу, В/м.
# Значения ниже унаследованы из pyvaporate и НЕ физические:
# для W порог ~5.7e10 В/м, задавайте явно в setup.yaml.
_DEFAULT_E_FIELDS = {
    0: 57e-9, 1: 27e-9, 2: 37e-9, 3: 47e-9, 4: 57e-9,
    5: 67e-9, 6: 77e-9, 7: 87e-9, 8: 97e-9, 9: 107e-9,
}

DEFAULTS = {
    "workdir": "./vaporate_run",
    "cleanup": False,          # удалять тяжёлые файлы TAPSim после шага
    "random_seed": 42,
    "emitter": {
        "elements": {
            "W": {
                "mass": 183.85,
                "charge": 3,
                "fract_occ": 1.0,
                "e_fields": dict(_DEFAULT_E_FIELDS),
            }
        },
        "source": {
            "node_file": "none",   # готовый node-файл (путь) или "none"
            "uc_file": "none",     # файл элементарной ячейки (POSCAR/XYZ/...) или "none"
        },
        "basis": "BCC",
        # None -> справочное значение из ASE; лучше задавать явно,
        # согласованно с потенциалом
        "lattice_constant": None,
        "orientation": {"z": [1, 1, 0], "x": "auto", "y": "auto"},
        "radius": 50.0,            # радиус кончика, ангстремы
        "side_height": 25.0,       # высота цилиндра до полусферы, ангстремы
        "vacuum_radius": 25.0,     # толщина решёточной вакуумной оболочки, ангстремы
    },
    "evaporation": {
        "tapsim_bin": "~/bin/tapsim",
        "meshgen_bin": "~/bin/meshgen",
        "total_events": "10%",     # число или проценты от числа атомов
        "events_per_step": "2%",
        "voltage": 1000.0,         # потенциал атомов/дна, В
        "temperature": 0.0,        # TEMPERATURE в mesh.cfg
        "activation_energy": 1.0,  # EVAPORATION_ACTIVATION_ENERGY
        "init_event_limit": None,  # --init-event-limit, если нужно
    },
    "lammps": {
        "enabled": True,
        "bin": "~/lammps/src/lmp_mpi",
        "cmd_prefix": "",          # напр. "mpirun -np 4" (у вас стабильно 1 ядро)
        "library_meam": "~/lammps/potentials/library.meam",
        "element_meam": "~/lammps/potentials/WL.meam",  # "" или none -> NULL
        # какие атомы релаксируем:
        #   surface_apex — поверхностные (CN < cn_bulk) не глубже apex_depth от апекса
        #   surface     — все поверхностные
        #   apex        — все в пределах apex_depth от апекса
        #   top_fraction— верхняя доля атомов по z
        #   all         — все атомы подвижны
        "mobile": {
            "mode": "surface_apex",
            "apex_depth": 40.0,    # ангстремы вниз от самого верхнего атома
            "cn_bulk": 8,          # CN объёмного атома (BCC c cutoff 3.0 -> 8)
            "top_fraction": 0.05,
        },
        "buffer": 8.0,             # замороженная оболочка вокруг подвижной зоны, A
        "cn_cutoff": 3.0,          # cutoff координационного числа, A
        "md": {"steps": 0, "temperature": 300.0, "timestep": 0.001},
        "minimize": {
            "style": "fire",       # fire надёжнее cg для "рыхлых" поверхностей
            "etol": 0.0,           # 0 -> сходимость только по силе (etol у FIRE
                                   # срабатывает преждевременно)
            "ftol": 1.0e-3,        # эВ/A; достаточно для релаксации поверхности
            "maxiter": 10000,
            "maxeval": 100000,
        },
    },
}


def _deep_merge(base, override):
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path):
    """Загрузить setup.yaml поверх значений по умолчанию."""
    with open(path) as f:
        user_cfg = yaml.safe_load(f) or {}
    cfg = _deep_merge(DEFAULTS, user_cfg)

    # свои elements полностью заменяют дефолтный W, а не дополняют его
    if "emitter" in user_cfg and "elements" in user_cfg.get("emitter", {}):
        cfg["emitter"]["elements"] = copy.deepcopy(user_cfg["emitter"]["elements"])
        for el, spec in cfg["emitter"]["elements"].items():
            spec.setdefault("fract_occ", 1.0)
            spec.setdefault("e_fields", dict(_DEFAULT_E_FIELDS))
            if "mass" not in spec or "charge" not in spec:
                raise ValueError(f"Для элемента {el} нужно задать mass и charge")
            # YAML отдаёт ключи e_fields как int или str — нормализуем в int
            spec["e_fields"] = {int(k): float(v) for k, v in spec["e_fields"].items()}

    for key in ("tapsim_bin", "meshgen_bin"):
        cfg["evaporation"][key] = os.path.expanduser(str(cfg["evaporation"][key]))
    for key in ("bin", "library_meam", "element_meam"):
        cfg["lammps"][key] = os.path.expanduser(str(cfg["lammps"][key]))
    cfg["workdir"] = os.path.abspath(os.path.expanduser(str(cfg["workdir"])))
    for key in ("node_file", "uc_file"):
        val = str(cfg["emitter"]["source"][key])
        if val.lower() != "none":
            cfg["emitter"]["source"][key] = os.path.abspath(os.path.expanduser(val))
        else:
            cfg["emitter"]["source"][key] = "none"
    return cfg


def element_base_ids(cfg):
    """{элемент: базовый ID} — 10, 20, 30... в порядке объявления."""
    ids, n = {}, 10
    for el in cfg["emitter"]["elements"]:
        ids[el] = n
        n += 10
    return ids


def resolve_events(value, n_atoms):
    """'5%' -> число событий от n_atoms; число -> само число."""
    if isinstance(value, str) and "%" in value:
        frac = float(value.replace("%", "")) / 100.0
        return max(1, int(round(frac * n_atoms)))
    return int(value)
