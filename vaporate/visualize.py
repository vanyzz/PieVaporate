"""Графики и анимации по готовому каталогу прогона.

Читает step_*/results_data.* (события испарения), step_*/mesh_out.txt
(форма кончика) и run_stats.csv. Ничего не пересчитывает.
"""

import glob
import os

import numpy as np

M2A = 1e10  # метры -> ангстремы


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _step_dirs(run_dir):
    out = []
    for d in sorted(glob.glob(os.path.join(str(run_dir), "step_*"))):
        try:
            n = int(os.path.basename(d).split("_")[1])
        except (IndexError, ValueError):
            continue
        out.append((n, d))
    return sorted(out)


def read_events(run_dir):
    """Все события испарения -> структурированный массив.

    Колонки results_data: index, id, number, voltage, startX..Z, stopX..Z, ...
    """
    recs = []
    for n, d in _step_dirs(run_dir):
        if n == 0:
            continue
        for path in sorted(glob.glob(os.path.join(d, "results_data*"))):
            with open(path) as f:
                for line in f:
                    cols = line.split()   # TAPSim пишет табами, но терпим и пробелы
                    if len(cols) < 10:
                        continue
                    try:
                        recs.append((n, int(cols[1]), float(cols[3]),
                                     float(cols[4]), float(cols[5]),
                                     float(cols[6]),
                                     float(cols[7]), float(cols[8])))
                    except ValueError:
                        continue  # строки заголовка
    if not recs:
        raise RuntimeError(f"В {run_dir} не найдено событий испарения")
    dt = np.dtype([("step", "i4"), ("id", "i4"), ("voltage", "f8"),
                   ("sx", "f8"), ("sy", "f8"), ("sz", "f8"),
                   ("dx", "f8"), ("dy", "f8")])
    return np.array(recs, dtype=dt)


def read_mesh_fast(path):
    """Быстрое чтение node-файла: только координаты (A) и id."""
    with open(path) as f:
        header = f.readline().split()
        n = int(header[1])
        data = np.loadtxt(f, usecols=(0, 1, 2, 3), max_rows=n)
    return data[:, :3] * M2A, data[:, 3].astype(np.int64)


def available_shapes(run_dir):
    """Шаги, для которых сохранена форма (mesh_out.txt / mesh.txt)."""
    out = []
    for n, d in _step_dirs(run_dir):
        p = os.path.join(d, "mesh_out.txt" if n else "mesh.txt")
        if os.path.exists(p):
            out.append((n, p))
    return out


def summary(run_dir, out_png="summary.png"):
    """Сводка прогона: 4 панели."""
    plt = _mpl()
    ev = read_events(run_dir)
    steps = np.unique(ev["step"])
    cn = np.array([(ev["id"][ev["step"] == s] - 10).mean() for s in steps])
    volt = np.array([ev["voltage"][ev["step"] == s].mean() for s in steps])

    stats_path = os.path.join(str(run_dir), "run_stats.csv")
    stats = None
    if os.path.exists(stats_path):
        stats = np.genfromtxt(stats_path, delimiter=",", names=True)

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    ax[0, 0].plot(steps, cn, lw=0.8, color="steelblue")
    k = max(1, len(steps) // 40)
    if len(steps) > 20 and k >= 3:
        sm = np.convolve(cn, np.ones(k) / k, mode="valid")
        ax[0, 0].plot(steps[k - 1:], sm, lw=2, color="darkred",
                      label=f"скользящее среднее ({k})")
        ax[0, 0].legend()
    ax[0, 0].set_xlabel("шаг"); ax[0, 0].set_ylabel("средний CN испарённых")
    ax[0, 0].set_title("Координационное число испаряемых атомов")

    ax[0, 1].plot(steps, volt, lw=0.8, color="seagreen")
    if len(steps) > 20 and k >= 3:
        sm = np.convolve(volt, np.ones(k) / k, mode="valid")
        ax[0, 1].plot(steps[k - 1:], sm, lw=2, color="darkred")
    ax[0, 1].set_xlabel("шаг"); ax[0, 1].set_ylabel("напряжение, В")
    ax[0, 1].set_title("Кривая испарения")

    classes = np.unique(ev["id"])
    counts = [np.count_nonzero(ev["id"] == c) for c in classes]
    ax[1, 0].bar([c - 10 for c in classes], counts, color="slateblue")
    ax[1, 0].set_xlabel("координационное число"); ax[1, 0].set_ylabel("событий")
    ax[1, 0].set_title(f"Распределение по классам CN (всего {len(ev)})")

    if stats is not None and stats.size > 1:
        ax[1, 1].plot(stats["step"], stats["max_disp_A"], lw=0.8,
                      color="darkorange")
        ax[1, 1].set_xlabel("шаг")
        ax[1, 1].set_ylabel("макс. смещение при релаксации, $\\AA$")
        ax[1, 1].set_title("Отклик поверхности на испарение")
    else:
        ax[1, 1].axis("off")

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def origin_map(run_dir, out_png="origin_map.png"):
    """Откуда улетали атомы: вид сверху и сбоку, цвет = номер шага."""
    plt = _mpl()
    ev = read_events(run_dir)
    x, y, z = ev["sx"] * M2A, ev["sy"] * M2A, ev["sz"] * M2A
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    s0 = ax[0].scatter(x, y, c=ev["step"], s=6, cmap="viridis")
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("x, $\\AA$"); ax[0].set_ylabel("y, $\\AA$")
    ax[0].set_title("Точки испарения, вид сверху")
    fig.colorbar(s0, ax=ax[0], label="шаг")

    r = np.hypot(x, y) * np.sign(x)
    s1 = ax[1].scatter(r, z, c=ev["step"], s=6, cmap="viridis")
    ax[1].set_aspect("equal")
    ax[1].set_xlabel("радиус (со знаком x), $\\AA$")
    ax[1].set_ylabel("z, $\\AA$")
    ax[1].set_title("Точки испарения, вид сбоку")
    fig.colorbar(s1, ax=ax[1], label="шаг")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def profiles(run_dir, out_png="profiles.png", n_curves=8):
    """Профили формы z(r): огибающая по радиальным поясам."""
    plt = _mpl()
    shapes = available_shapes(run_dir)
    if len(shapes) < 2:
        raise RuntimeError("нужно хотя бы два сохранённых mesh-файла")
    pick = [shapes[i] for i in
            np.linspace(0, len(shapes) - 1, min(n_curves, len(shapes))).astype(int)]
    fig, ax = plt.subplots(figsize=(9, 7))
    cmap = plt.get_cmap("plasma")
    for k, (n, path) in enumerate(pick):
        coords, ids = read_mesh_fast(path)
        at = coords[ids >= 10]
        r = np.hypot(at[:, 0], at[:, 1])
        bins = np.arange(0, r.max() + 2.0, 2.0)
        idx = np.digitize(r, bins)
        rr, zz = [], []
        for b in range(1, len(bins)):
            sel = idx == b
            if sel.sum() > 3:
                rr.append(0.5 * (bins[b - 1] + bins[b]))
                zz.append(at[sel, 2].max())
        ax.plot(rr, zz, color=cmap(k / max(1, len(pick) - 1)),
                label=f"шаг {n}", lw=1.6)
    ax.set_xlabel("радиус, $\\AA$"); ax.set_ylabel("высота поверхности, $\\AA$")
    ax.set_title("Эволюция формы кончика")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def _writer(out_path, fps):
    import shutil
    import matplotlib.animation as anim
    if out_path.lower().endswith(".mp4") and shutil.which("ffmpeg"):
        return anim.FFMpegWriter(fps=fps, bitrate=2400)
    return anim.PillowWriter(fps=fps)


def _fix_ext(out_path):
    """Без ffmpeg mp4 не записать — молча переключаемся на GIF."""
    import shutil
    if out_path.lower().endswith(".mp4") and not shutil.which("ffmpeg"):
        return out_path[:-4] + ".gif"
    return out_path


def animate_detector(run_dir, out_path="detector.mp4", every=4, fps=10,
                     frames_dir=None):
    """Накопительная детекторная карта: точки добавляются по шагам."""
    plt = _mpl()
    out_path = _fix_ext(out_path)
    ev = read_events(run_dir)
    steps = np.unique(ev["step"])[::every]
    x, y = ev["dx"], ev["dy"]
    lim = 1.05 * max(np.abs(x).max(), np.abs(y).max())

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xlabel("x детектора, м"); ax.set_ylabel("y детектора, м")
    scat = ax.scatter([], [], s=2, c="k")
    title = ax.set_title("")

    writer = _writer(out_path, fps)
    if frames_dir:
        os.makedirs(frames_dir, exist_ok=True)
    with writer.saving(fig, out_path, dpi=110):
        for k, s in enumerate(steps):
            m = ev["step"] <= s
            scat.set_offsets(np.column_stack([x[m], y[m]]))
            title.set_text(f"шаг {s}, событий {m.sum()}")
            writer.grab_frame()
            if frames_dir:
                fig.savefig(os.path.join(frames_dir, f"det_{k:04d}.png"), dpi=110)
    plt.close(fig)
    return out_path


def animate_shape(run_dir, out_path="shape.mp4", every=1, fps=10,
                  frames_dir=None, slab=30.0):
    """Форма кончика: вид сверху (цвет = глубина от апекса) и профиль сбоку.

    slab — толщина показываемого слоя от ТЕКУЩЕГО апекса, ангстремы.
    Окно следует за отступающей поверхностью, иначе к концу прогона
    в срез попадает всё меньшая верхушка и кажется, что кончик сужается.
    """
    plt = _mpl()
    out_path = _fix_ext(out_path)
    shapes = available_shapes(run_dir)[::every]
    if len(shapes) < 2:
        raise RuntimeError("нужно хотя бы два сохранённых mesh-файла; "
                           "проверьте, не удалены ли mesh_out.txt")
    coords0, ids0 = read_mesh_fast(shapes[0][1])
    at0 = coords0[ids0 >= 10]
    lim = 1.05 * np.hypot(at0[:, 0], at0[:, 1]).max()
    zmin, zmax = at0[:, 2].min(), at0[:, 2].max()

    fig, ax = plt.subplots(1, 2, figsize=(14, 6.5))
    writer = _writer(out_path, fps)
    if frames_dir:
        os.makedirs(frames_dir, exist_ok=True)
    with writer.saving(fig, out_path, dpi=110):
        for k, (n, path) in enumerate(shapes):
            coords, ids = read_mesh_fast(path)
            at = coords[ids >= 10]
            # срез отсчитывается от ТЕКУЩЕГО апекса: поверхность отступает
            # по мере испарения, и неподвижное окно за ней не поспевает
            ztop = at[:, 2].max()
            top = at[at[:, 2] > ztop - slab]
            for a in ax:
                a.clear()
            ax[0].scatter(top[:, 0], top[:, 1], c=top[:, 2] - ztop, s=4,
                          cmap="viridis", vmin=-slab, vmax=0)
            ax[0].set_xlim(-lim, lim); ax[0].set_ylim(-lim, lim)
            ax[0].set_aspect("equal")
            ax[0].set_title(f"вид сверху, шаг {n} "
                            f"(апекс z={ztop:.1f} $\\AA$)")
            ax[0].set_xlabel("x, $\\AA$"); ax[0].set_ylabel("y, $\\AA$")

            side = at[np.abs(at[:, 1]) < 4.0]
            ax[1].scatter(side[:, 0], side[:, 2], s=4, c="steelblue")
            ax[1].set_xlim(-lim, lim); ax[1].set_ylim(zmin, zmax + 5)
            ax[1].set_aspect("equal")
            ax[1].set_title(f"сечение y$\\approx$0, атомов {len(at)}")
            ax[1].set_xlabel("x, $\\AA$"); ax[1].set_ylabel("z, $\\AA$")
            fig.tight_layout()
            writer.grab_frame()
            if frames_dir:
                fig.savefig(os.path.join(frames_dir, f"shape_{k:04d}.png"),
                            dpi=110)
    plt.close(fig)
    return out_path
