"""Отрисовка структуры oblivious-дерева в стиле sklearn.tree.plot_tree.

Oblivious-дерево — полное двоичное дерево глубины ``depth_``: на уровне ``d``
ко всем узлам применяется один и тот же сплит ``splits_[d]``. Индекс листа —
это биты пути (первый сплит — старший бит), ровно как в
``ObliviousDecisionTreeRegressor``.
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_oblivious_tree(
    model,
    X=None,
    y=None,
    feature_names=None,
    ax=None,
    figsize=None,
    fontsize=10,
    precision=4,
    cmap="coolwarm",
    label_edges=True,
):
    """Рисует обученное oblivious-дерево, как plot_tree из sklearn.tree.

    Параметры
    ----------
    model : ObliviousDecisionTreeRegressor
        Обученная модель (после ``fit``).
    X, y : array-like, необязательно
        Данные, по которым считаются ``mse`` / ``samples`` / ``value``
        в узлах (обычно — обучающая выборка). Если не переданы,
        рисуется только структура: условия сплитов и значения листьев.
    feature_names : list[str], необязательно
        Имена признаков. По умолчанию берутся из столбцов X, если X —
        DataFrame, иначе используются ``X[0]``, ``X[1]``, ...
    ax : matplotlib.axes.Axes, необязательно
        Оси, на которых рисовать. Если None — создаётся новая фигура.
    figsize : tuple, необязательно
        Размер автоматически создаваемой фигуры (по умолчанию
        подбирается под число листьев и глубину).
    fontsize : int
        Размер шрифта в узлах.
    precision : int
        Число знаков после запятой в числах.
    cmap : str или matplotlib Colormap
        Раскраска узлов по значению ``value``.
    label_edges : bool
        Подписывать ли рёбра (``<=`` — влево, ``>`` — вправо).

    Возвращает
    -------
    ax : matplotlib.axes.Axes
    """
    if not hasattr(model, "splits_") or not hasattr(model, "leaf_values_"):
        raise ValueError("Модель не обучена: сначала вызовите fit().")
    if (X is None) != (y is None):
        raise ValueError("X и y нужно передавать вместе.")

    # --- подготовка данных -------------------------------------------------
    if feature_names is None and X is not None:
        try:
            feature_names = list(X.columns)  # X — pandas.DataFrame
        except AttributeError:
            pass
    if X is not None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if len(X) != len(y):
            raise ValueError("X и y имеют разную длину.")

    def fname(j):
        return feature_names[j] if feature_names is not None else f"X[{j}]"

    def fmt(v):
        return "nan" if not np.isfinite(v) else str(round(float(v), precision))

    depth = int(model.depth_)
    n_leaves = 2**depth

    # --- статистики узлов (если переданы данные) ---------------------------
    # Индекс листа считается так же, как в predict: бит уровня d равен 1,
    # если X[:, feature_d] > threshold_d. Узел (d, i) — верхние d бит листа.
    stats = {}
    if X is not None:
        leaf_idx = np.zeros(len(y), dtype=int)
        for split in model.splits_:
            leaf_idx = 2 * leaf_idx + (
                X[:, split["feature"]] > split["threshold"]
            ).astype(int)
        for d in range(depth + 1):
            codes = leaf_idx >> (depth - d)
            k = 2**d
            cnt = np.bincount(codes, minlength=k)
            tot = np.bincount(codes, weights=y, minlength=k)
            sq = np.bincount(codes, weights=y * y, minlength=k)
            for i in range(k):
                n = int(cnt[i])
                if n:
                    mean = tot[i] / n
                    mse = max(sq[i] / n - mean * mean, 0.0)
                else:
                    mean = np.nan
                    mse = np.nan
                stats[(d, i)] = (n, mean, mse)

    leaf_values = np.asarray(model.leaf_values_, dtype=float)

    def node_value(d, i):
        if d == depth:
            return leaf_values[i]
        st = stats.get((d, i))
        return st[1] if st is not None and st[0] > 0 else np.nan

    # --- раскраска узлов по value --------------------------------------------
    cm = plt.get_cmap(cmap)
    values = [
        node_value(d, i)
        for d in range(depth + 1)
        for i in range(2**d)
    ]
    finite = [v for v in values if np.isfinite(v)]
    vmin = min(finite) if finite else 0.0
    vmax = max(finite) if finite else 1.0
    if vmin == vmax:
        vmax = vmin + 1.0

    def facecolor(d, i, pastel):
        v = node_value(d, i)
        if not np.isfinite(v):
            return "#f0f0f0"
        rgb = cm((v - vmin) / (vmax - vmin))
        if pastel:  # внутренние узлы — приглушённый цвет
            rgb = tuple(c + (1.0 - c) * 0.65 for c in rgb)
        return rgb

    # --- раскладка ------------------------------------------------------------
    # Узел (d, i): x — ровно над серединой своих потомков, y — уровень
    # (корень сверху, листья внизу).
    positions = {
        (d, i): ((2 * i + 1) / 2 ** (d + 1), depth - d)
        for d in range(depth + 1)
        for i in range(2**d)
    }

    if ax is None:
        if figsize is None:
            figsize = (
                max(1.25 * n_leaves, 6.0),
                max(1.6 * (depth + 1), 3.0),
            )
        _, ax = plt.subplots(figsize=figsize)

    # --- рёбра ----------------------------------------------------------------
    for d in range(depth):
        for i in range(2**d):
            px, py = positions[(d, i)]
            for bit, child in ((0, 2 * i), (1, 2 * i + 1)):
                cx, cy = positions[(d + 1, child)]
                ax.plot([px, cx], [py, cy], color="#555555", lw=1.2, zorder=1)
                if label_edges:
                    ax.text(
                        (px + cx) / 2,
                        (py + cy) / 2,
                        "<=" if bit == 0 else ">",
                        fontsize=max(fontsize - 2, 6),
                        ha="center",
                        va="center",
                        color="#333333",
                        zorder=3,
                    )

    # --- узлы --------------------------------------------------------------------
    for (d, i), (x, yy) in positions.items():
        if d < depth:
            split = model.splits_[d]
            lines = [f"{fname(split['feature'])} <= {fmt(split['threshold'])}"]
            st = stats.get((d, i))
            if st is not None:
                n, mean, mse = st
                if n > 0:
                    lines += [
                        f"mse = {fmt(mse)}",
                        f"samples = {n}",
                        f"value = {fmt(mean)}",
                    ]
                else:
                    lines.append("samples = 0")
            color = facecolor(d, i, pastel=True)
        else:
            lines = []
            st = stats.get((depth, i))
            if st is not None:
                n, _, mse = st
                lines += [f"mse = {fmt(mse)}", f"samples = {n}"]
            lines.append(f"value = {fmt(node_value(depth, i))}")
            color = facecolor(depth, i, pastel=False)

        ax.text(
            x,
            yy,
            "\n".join(lines),
            ha="center",
            va="center",
            fontsize=fontsize,
            zorder=2,
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor=color,
                edgecolor="#2f2f2f",
                linewidth=0.8,
            ),
        )

    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.7, depth + 0.7)
    ax.axis("off")
    return ax


if __name__ == "__main__":
    # Демо. Класс ObliviousDecisionTreeRegressor должен быть определён выше
    # или импортирован из вашего модуля, например:
    #   from oblivious_tree import ObliviousDecisionTreeRegressor
    try:
        model_cls = ObliviousDecisionTreeRegressor
    except NameError:
        raise SystemExit(
            "Определите или импортируйте ObliviousDecisionTreeRegressor "
            "перед запуском демо."
        )

    rng = np.random.default_rng(42)
    X = rng.uniform(-3, 3, size=(400, 4))
    y = np.sin(X[:, 0]) + 0.4 * X[:, 1] ** 2 + rng.normal(0, 0.1, len(X))

    model = model_cls(max_depth=3, min_samples_leaf=10).fit(X, y)

    ax = plot_oblivious_tree(
        model,
        X,
        y,
        feature_names=["x0", "x1", "x2", "x3"],
        fontsize=9,
    )
    ax.figure.savefig("oblivious_tree.png", dpi=150, bbox_inches="tight")
    plt.show()
