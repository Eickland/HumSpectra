"""Порт ``nomspectra/draw.py`` → HumSpectra.

[NOM-SRC: draw.py:30-529] Визуализация: масс-спектр, scatter/KDE, Ван-Кревелен,
карта ошибки, диаграмма Венна.

Импорты matplotlib/seaborn/matplotlib_venn сделаны локальными, чтобы модуль
можно было использовать в headless-сервисе; стадия ``plot/nom_figures``
принудительно включает backend ``Agg``.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple, Union

import numpy as np

from .spectrum import NomSpectrum


def spectrum(spec: NomSpectrum,
             xlim: Tuple[Optional[float], Optional[float]] = (None, None),
             ylim: Tuple[Optional[float], Optional[float]] = (None, None),
             color: str = "black",
             ax=None,
             title: Optional[Union[str, bool]] = None,
             **kwargs) -> None:
    """[NOM-SRC: draw.py:30-103 spectrum] Палочный масс-спектр."""
    import matplotlib.pyplot as plt

    df = spec.copy().table

    mass = df["mass"].values
    if xlim[0] is None:
        xlim = (mass.min(), xlim[1])
    if xlim[1] is None:
        xlim = (xlim[0], mass.max())

    intensity = df["intensity"].values
    intensity = intensity[(xlim[0] <= mass) & (mass <= xlim[1])]
    mass = mass[(xlim[0] <= mass) & (mass <= xlim[1])]

    M = np.zeros((len(mass), 3))
    M[:, 0] = mass
    M[:, 1] = mass
    M[:, 2] = mass
    M = M.reshape(-1)

    I = np.zeros((len(intensity), 3))
    I[:, 1] = intensity
    I = I.reshape(-1)

    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 4), dpi=75)

    ax.plot(M, I, color=color, linewidth=0.2, **kwargs)
    ax.plot([xlim[0], xlim[1]], [0, 0], color=color, linewidth=0.2, **kwargs)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("m/z, Da")
    ax.set_ylabel("Intensity")

    if title is None:
        if "name" in spec.metadata:
            title = f'{spec.metadata["name"]}, {len(spec.table)} peaks'
        else:
            title = f"{len(spec.table)} peaks"
    if title:
        plt.title(title)


def scatter(spec: NomSpectrum, x: str, y: str,
            xlim: Tuple[Optional[float], Optional[float]] = (None, None),
            ylim: Tuple[Optional[float], Optional[float]] = (None, None),
            volume: str = "intensity",
            color: Optional[str] = None,
            alpha: float = 0.3,
            size: Optional[float] = None,
            size_power: Optional[float] = None,
            ax=None,
            title: Optional[Union[str, bool]] = None,
            **kwargs) -> None:
    """[NOM-SRC: draw.py:105-200 scatter] Scatter по колонкам таблицы."""
    import matplotlib.pyplot as plt

    if x not in spec.table:
        raise Exception(f"Value {x} is not in spectrum table. Calculate it before")
    if y not in spec.table:
        raise Exception(f"Value {y} is not in spectrum table. Calculate it before")

    spec = spec.copy().drop_unassigned()

    if volume == "None":
        if size is None:
            raise Exception("when wolume is 'None' there must be size value")
        s = size
    else:
        s = spec.table[volume] / spec.table[volume].median()
        if size_power is not None:
            s = np.power(s, size_power)
        if size is not None:
            s = s * size

    if color is None:
        spec.table["color"] = "blue"
        if "N" in spec.table:
            spec.table.loc[(spec.table["C"] > 0) & (spec.table["H"] > 0) &
                           (spec.table["O"] > 0) & (spec.table["N"] > 0), "color"] = "orange"
        if "S" in spec.table:
            spec.table.loc[(spec.table["C"] > 0) & (spec.table["H"] > 0) & (spec.table["O"] > 0) &
                           (spec.table["N"] < 1) & (spec.table["S"] > 0), "color"] = "green"
            spec.table.loc[(spec.table["C"] > 0) & (spec.table["H"] > 0) & (spec.table["O"] > 0) &
                           (spec.table["N"] > 0) & (spec.table["S"] > 0), "color"] = "red"
        c = spec.table["color"]
    else:
        c = color

    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 4), dpi=75)

    ax.scatter(x=spec.table[x], y=spec.table[y], c=c, alpha=alpha, s=s, **kwargs)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel(x)
    ax.set_ylabel(y)

    if title is None:
        if "name" in spec.metadata:
            title = f'{spec.metadata["name"]}, {len(spec.drop_unassigned())} formulas'
        else:
            title = f"{len(spec.drop_unassigned())} formulas"
    if title:
        plt.title(title)


def scatter_density(spec: NomSpectrum, x: str, y: str,
                    xlim: Tuple[Optional[float], Optional[float]] = (None, None),
                    ylim: Tuple[Optional[float], Optional[float]] = (None, None),
                    volume: str = "intensity",
                    color: Optional[str] = None,
                    alpha: float = 0.3,
                    size: Optional[float] = None,
                    size_power: Optional[float] = None,
                    ax=None,
                    title: Optional[Union[str, bool]] = None,
                    **kwargs) -> None:
    """[NOM-SRC: draw.py:202-284 scatter_density] Scatter + маргинальные плотности."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    if x not in spec.table:
        raise Exception(f"Value {x} is not in spectrum table. Calculate it before")
    if y not in spec.table:
        raise Exception(f"Value {y} is not in spectrum table. Calculate it before")

    if ax is None:
        fig = plt.figure(figsize=(6, 6), dpi=100)
        gs = GridSpec(4, 4)
        ax = fig.add_subplot(gs[1:4, 0:3])
        ax_x = fig.add_subplot(gs[0, 0:3])
        ax_y = fig.add_subplot(gs[1:4, 3])
    else:
        ax, ax_x, ax_y = ax

    scatter(spec, x=x, y=y, xlim=xlim, ylim=ylim, volume=volume, color=color, alpha=alpha,
            size=size, size_power=size_power, ax=ax, title=False, **kwargs)

    density(spec, col=x, color=color, ax=ax_x, xlim=xlim, title=False)
    ax_x.set_axis_off()

    density(spec, col=y, color=color, ax=ax_y, ylim=ylim, vertical=True, title=False)
    ax_y.set_axis_off()

    if title is None:
        if "name" in spec.metadata:
            title = f'{spec.metadata["name"]}, {len(spec.drop_unassigned())} formulas'
        else:
            title = f"{len(spec.drop_unassigned())} formulas"
    if title:
        plt.title(title)


def density(spec: NomSpectrum, col: str,
            xlim: Tuple[Optional[float], Optional[float]] = (None, None),
            ylim: Tuple[Optional[float], Optional[float]] = (None, None),
            color: str = "blue",
            ax=None,
            title: Optional[Union[str, bool]] = None,
            vertical: bool = False,
            **kwargs) -> None:
    """[NOM-SRC: draw.py:286-354 density] Взвешенная KDE по колонке."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    if col not in spec.table:
        raise Exception(f"Value {col} is not in spectrum table. Calculate it before")

    spec = spec.copy().drop_unassigned()
    total_int = spec.table["intensity"].sum()

    x = np.linspace(spec.table[col].min(), spec.table[col].max(), 100)
    oc = np.array([])

    for i, el in enumerate(x[1:]):
        s = spec.table.loc[(spec.table[col] > x[i - 1]) & (spec.table[col] <= el), "intensity"].sum()
        coun = len(spec.table) * s / total_int
        m = (x[i - 1] + x[i]) / 2
        oc = np.append(oc, [m] * int(coun))

    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 4), dpi=75)

    if vertical:
        sns.kdeplot(y=oc, ax=ax, color=color, fill=True, alpha=0.1, bw_adjust=2, **kwargs)
    else:
        sns.kdeplot(x=oc, ax=ax, color=color, fill=True, alpha=0.1, bw_adjust=2, **kwargs)
    ax.set_xlabel(col)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    if title is None:
        if "name" in spec.metadata:
            title = f'{spec.metadata["name"]}, {len(spec.drop_unassigned())} formulas'
        else:
            title = f"{len(spec.drop_unassigned())} formulas"
    if title:
        plt.title(title)


def density_2D(spec: NomSpectrum, x: str, y: str,
               xlim: Tuple[Optional[float], Optional[float]] = (None, None),
               ylim: Tuple[Optional[float], Optional[float]] = (None, None),
               cmap: str = "YlGnBu", shade: bool = True,
               title: Optional[Union[str, bool]] = None, ax=None, **kwargs) -> None:
    """[NOM-SRC: draw.py:356-417 density_2D] Двумерная KDE."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    if x not in spec.table:
        raise Exception(f"Value {x} is not in spectrum table. Calculate it before")
    if y not in spec.table:
        raise Exception(f"Value {y} is not in spectrum table. Calculate it before")

    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 4), dpi=75)

    sns.kdeplot(x=spec.table[x], y=spec.table[y], ax=ax, cmap=cmap, fill=shade, **kwargs)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    if title is None:
        if "name" in spec.metadata:
            title = f'{spec.metadata["name"]}, {len(spec.drop_unassigned())} formulas'
        else:
            title = f"{len(spec.drop_unassigned())} formulas"
    if title:
        plt.title(title)


def vk(spec: NomSpectrum, func: Optional[Callable] = None, ax=None,
       title: Optional[Union[str, bool]] = None, *args, **kwargs) -> None:
    """[NOM-SRC: draw.py:419-460 vk] Диаграмма Ван-Кревелена (O/C vs H/C)."""
    import matplotlib.pyplot as plt

    if "O/C" or "H/C" not in spec.table:
        spec = spec.hc_oc()

    if func is None:
        func = scatter

    func(spec=spec, x="O/C", y="H/C", xlim=(0, 1), ylim=(0, 2.2), ax=ax, title=False, *args, **kwargs)

    if title is None:
        if "name" in spec.metadata:
            title = f'{spec.metadata["name"]}, {len(spec.drop_unassigned())} formulas'
        else:
            title = f"{len(spec.drop_unassigned())} formulas"
    if title:
        plt.title(title)


def show_error(spec: NomSpectrum) -> None:
    """[NOM-SRC: draw.py:462-478 show_error] Ошибка ppm от массы."""
    import matplotlib.pyplot as plt

    if "rel_error" not in spec.table:
        spec = spec.calc_error()

    fig, ax = plt.subplots(figsize=(4, 4), dpi=75)
    ax.scatter(spec.table["mass"], spec.table["rel_error"], s=0.1)
    ax.set_xlabel("m/z, Da")
    ax.set_ylabel("error, ppm")


def venn(spec1: NomSpectrum, spec2: NomSpectrum, spec3: Optional[NomSpectrum] = None,
         labels: Optional[Sequence[str]] = None, ax=None,
         title: Optional[Union[str, bool]] = None, **kwargs):
    """[NOM-SRC: draw.py:480-529 venn] Диаграмма Венна по ``calc_mass``.

    Требует пакет ``matplotlib-venn`` (в NOMspectra — жёсткая зависимость).
    """
    import matplotlib.pyplot as plt
    from matplotlib_venn import venn2, venn3

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4), dpi=75)

    s1 = set(spec1.table["calc_mass"].dropna().values)
    s2 = set(spec2.table["calc_mass"].dropna().values)

    if spec3 is None:
        v = 2
    else:
        v = 3
        s3 = set(spec3.table["calc_mass"].dropna().values)

    if labels is None:
        labels = [f"spec{i}" for i in range(1, v + 1)]

    if v == 2:
        venn2(subsets=[s1, s2], set_labels=labels, ax=ax)
    else:
        venn3(subsets=[s1, s2, s3], set_labels=labels, ax=ax)

    if title is not None:
        ax.set_title(title)
