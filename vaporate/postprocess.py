"""Постобработка: детекторная карта из stopX/stopY всех шагов."""

import csv
import glob
import os

import numpy as np

from vaporate.tapsim import parse_results


def collect_hits(run_dir):
    """Собрать все испарения из step_*/results_data* -> массив записей."""
    rows = []
    step_dirs = sorted(glob.glob(os.path.join(str(run_dir), "step_*")))
    for d in step_dirs:
        step = int(os.path.basename(d).split("_")[1])
        if step == 0:
            continue
        for rec in parse_results(d):
            rows.append({
                "step": step, "number": rec.number, "id": rec.node_id,
                "start_x": rec.start[0], "start_y": rec.start[1],
                "start_z": rec.start[2],
                "stop_x": rec.stop[0], "stop_y": rec.stop[1],
                "stop_z": rec.stop[2],
            })
    return rows


def write_hits_csv(rows, path):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_xyz(run_dir, out_dir=None):
    """Снапшоты .xyz по шагам (для OVITO/VMD). Координаты в ангстремах.

    Символы элементов берутся из config_used.yaml прогона; если его нет —
    первый элемент считается W, остальные X2, X3...
    """
    import numpy as np

    from vaporate.nodefile import NodeFile

    run_dir = str(run_dir)
    out_dir = out_dir or os.path.join(run_dir, "xyz")
    os.makedirs(out_dir, exist_ok=True)

    symbols = ["W", "X2", "X3", "X4"]
    cfg_path = os.path.join(run_dir, "config_used.yaml")
    if os.path.exists(cfg_path):
        import yaml
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        symbols = list(cfg["emitter"]["elements"])

    written = []
    for d in sorted(glob.glob(os.path.join(run_dir, "step_*"))):
        step = int(os.path.basename(d).split("_")[1])
        mesh_file = os.path.join(d, "mesh.txt" if step == 0 else "mesh_out.txt")
        if not os.path.exists(mesh_file):
            continue
        nf = NodeFile.read(mesh_file)
        mask = nf.atom_mask
        coords = nf.coords[mask] * 1e10
        el_idx = (nf.ids[mask] // 10 - 1).astype(int)
        path = os.path.join(out_dir, f"step_{step:03d}.xyz")
        with open(path, "w") as f:
            f.write(f"{int(mask.sum())}\n")
            f.write(f"vaporate step {step}\n")
            for k in range(len(coords)):
                sym = symbols[el_idx[k]] if el_idx[k] < len(symbols) else "X"
                f.write(f"{sym} {coords[k, 0]:.6f} {coords[k, 1]:.6f} "
                        f"{coords[k, 2]:.6f}\n")
        written.append(path)
    if not written:
        raise RuntimeError(f"В {run_dir} не найдено сеток step_*/mesh_out.txt")
    return written


def detector_map(run_dir, out_png="detector_map.png", bins=200):
    """Скаттер + 2D-гистограмма точек прилёта на детектор."""
    rows = collect_hits(run_dir)
    if not rows:
        raise RuntimeError(f"В {run_dir} не найдено results_data с событиями")
    write_hits_csv(rows, os.path.join(str(run_dir), "detector_hits.csv"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.array([r["stop_x"] for r in rows])
    y = np.array([r["stop_y"] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    axes[0].plot(x, y, ".", markersize=2, color="k")
    axes[0].set_title(f"Детекторные попадания ({len(rows)} событий)")
    axes[0].set_aspect("equal")
    h = axes[1].hist2d(x, y, bins=bins, cmap="inferno")
    fig.colorbar(h[3], ax=axes[1])
    axes[1].set_title("Плотность попаданий")
    axes[1].set_aspect("equal")
    for ax in axes:
        ax.set_xlabel("stop X, м")
        ax.set_ylabel("stop Y, м")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png
