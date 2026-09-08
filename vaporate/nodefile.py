"""Чтение и запись node-файлов TAPSim.

Заголовок: ASCII <n> <withNumbers 0|1> <withPotentials 0|1>
Строка узла (разделитель — табуляция):  x  y  z  id  [number]  [potential]
Координаты в метрах; id: 0 вакуум, 1 top, 2 bottom, 3 sides, атомы >= 10.

Номера узлов пишутся всегда, чтобы сопоставление с results_data было
однозначным: без них TAPSim нумерует узлы по порядку строк.
"""

import numpy as np

BOUNDARY_IDS = (0, 1, 2, 3)  # vacuum, top, bottom, sides


class NodeFile:
    def __init__(self, coords, ids, numbers=None, potentials=None, comments=None):
        self.coords = np.asarray(coords, dtype=np.float64)   # (N, 3), метры
        self.ids = np.asarray(ids, dtype=np.int64)           # (N,)
        self.numbers = None if numbers is None else np.asarray(numbers, dtype=np.int64)
        self.potentials = None if potentials is None else np.asarray(
            potentials, dtype=np.float64)
        self.comments = list(comments) if comments else []
        if self.coords.shape[0] != self.ids.shape[0]:
            raise ValueError("coords и ids разной длины")

    @property
    def n_nodes(self):
        return int(self.coords.shape[0])

    @property
    def atom_mask(self):
        """Маска настоящих атомов (id >= 10)."""
        return self.ids >= 10

    @property
    def n_atoms(self):
        return int(np.count_nonzero(self.atom_mask))

    def ensure_numbers(self):
        """Гарантировать явные номера узлов 1..N (порядок строк файла)."""
        if self.numbers is None:
            self.numbers = np.arange(1, self.n_nodes + 1, dtype=np.int64)
        return self.numbers

    def copy(self):
        return NodeFile(
            self.coords.copy(), self.ids.copy(),
            None if self.numbers is None else self.numbers.copy(),
            None if self.potentials is None else self.potentials.copy(),
            list(self.comments),
        )

    @classmethod
    def read(cls, path):
        coords, ids, numbers, potentials, comments = [], [], [], [], []
        with open(path) as f:
            # заголовок: первая непустая строка не-комментарий
            header = ""
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith("#"):
                    comments.append(stripped)
                    continue
                header = stripped
                break
            if not header.startswith("ASCII"):
                raise ValueError(f"{path}: поддерживается только ASCII формат, "
                                 f"заголовок: {header!r}")
            parts = header.split()
            n_nodes = int(parts[1])
            with_numbers = bool(int(parts[2])) if len(parts) > 2 else False
            with_potentials = bool(int(parts[3])) if len(parts) > 3 else False

            n_read = 0
            for line in f:
                if n_read >= n_nodes:
                    stripped = line.strip()
                    if stripped:
                        comments.append(stripped)
                    continue
                if line.startswith("#"):
                    comments.append(line.strip())
                    continue
                # TAPSim делит строки по табуляции, но терпим и пробелы
                cols = line.rstrip("\n").split("\t")
                if len(cols) < 4:
                    cols = line.split()
                if len(cols) < 4:
                    raise ValueError(f"{path}: строка узла из <4 колонок: {line!r}")
                coords.append((float(cols[0]), float(cols[1]), float(cols[2])))
                ids.append(int(cols[3]))
                col = 4
                if with_numbers:
                    numbers.append(int(cols[col])); col += 1
                if with_potentials:
                    potentials.append(float(cols[col]))
                n_read += 1
        if n_read != n_nodes:
            raise ValueError(f"{path}: в заголовке {n_nodes} узлов, прочитано {n_read}")
        return cls(
            np.array(coords), np.array(ids),
            np.array(numbers) if numbers else None,
            np.array(potentials) if potentials else None,
            comments,
        )

    def write(self, path, with_numbers=True, with_potentials=False):
        if with_numbers:
            self.ensure_numbers()
        with open(path, "w") as f:
            f.write("ASCII {} {} {}\n".format(
                self.n_nodes, int(with_numbers), int(with_potentials)))
            num = self.numbers if with_numbers else None
            pot = self.potentials if (with_potentials and self.potentials is not None) else None
            for i in range(self.n_nodes):
                cols = [
                    format(self.coords[i, 0], ".9e"),
                    format(self.coords[i, 1], ".9e"),
                    format(self.coords[i, 2], ".9e"),
                    str(int(self.ids[i])),
                ]
                if num is not None:
                    cols.append(str(int(num[i])))
                if with_potentials:
                    cols.append(format(0.0 if pot is None else pot[i], ".9e"))
                f.write("\t".join(cols))
                f.write("\n")
            for c in self.comments:
                f.write(c + "\n")

    def index_by_number(self):
        """{номер узла: индекс строки} для сопоставления с results_data."""
        self.ensure_numbers()
        return {int(n): i for i, n in enumerate(self.numbers)}
