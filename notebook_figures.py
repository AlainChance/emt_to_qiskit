"""Drawings for the notebook and the Gradio interface: the electrical circuit as a graph, the choice of the time step, one step as a matrix, the heat in every step.
Every function shows its figure; with show=False it gives the figure back instead.

Copyright (c) 2026 Alain Chancé. MIT License, see the file LICENSE."""
import itertools
import numpy as np
import matplotlib.pyplot as plt
import emt_to_qiskit as e

BLUE, ORANGE, GREY, INK = "#2a78d6", "#c2540a", "#7a7974", "#2b2a28"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK, "figure.dpi": 110})


def done(figure, show):
    if show: plt.show();  return None
    plt.close(figure);  return figure


def places(nodes, pairs):
    """places of the nodes: distances on paper close to the distances in the graph, as few crossings as possible"""
    n = len(nodes)
    d = np.where(np.eye(n, dtype=bool), 0, np.inf)
    for a, b in pairs: d[a, b] = d[b, a] = 1
    for k in range(n): d = np.minimum(d, d[:, [k]] + d[[k]])
    d[np.isinf(d)] = 2
    w = 1 / (d + np.eye(n)) ** 2 - np.eye(n)
    L = np.linalg.pinv(np.diag(w.sum(1)) - w)
    turn = lambda p, q, r: (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    best = None
    for seed in range(30):
        x = np.random.default_rng(seed).normal(size=(n, 2))
        for _ in range(200):
            gap = np.linalg.norm(x[:, None] - x[None], axis=2) + np.eye(n)
            B = -w * d / gap;  np.fill_diagonal(B, 0);  B -= np.diag(B.sum(1))
            x = L @ B @ x
        cross = sum(turn(x[a], x[b], x[c]) * turn(x[a], x[b], x[f]) < 0 and turn(x[c], x[f], x[a]) * turn(x[c], x[f], x[b]) < 0
                    for (a, b), (c, f) in itertools.combinations(pairs, 2) if len({a, b, c, f}) == 4)
        stress = (w * (np.linalg.norm(x[:, None] - x[None], axis=2) - d) ** 2).sum()
        if best is None or (cross, stress) < best[0]: best = (cross, stress), x
    x = best[1] - best[1].mean(0)
    x = x @ np.linalg.svd(x)[2].T                                              # longest direction horizontal
    return x if x[0, 0] <= 0 else x * [-1, 1]                                  # first node on the left


def draw_network(net, show=True):
    """nodes as points, elements as labelled connections; parallel elements of one kind are already joined"""
    nodes = sorted({j[k] for j in net.branches for k in "ab"})
    groups = {}
    for j in net.branches: groups.setdefault(tuple(sorted((nodes.index(j["a"]), nodes.index(j["b"])))), []).append(j)
    x = places(nodes, list(groups))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for (a, b), js in groups.items():
        side = x[b] - x[a];  side = np.array([-side[1], side[0]])
        for k, j in enumerate(js):
            bend = .45 * (k - (len(js) - 1) / 2)
            t = np.linspace(0, 1, 41)[:, None]
            line = (1 - t) * x[a] + t * x[b] + 4 * bend * t * (1 - t) * side
            color = {"R": ORANGE, "V": GREY}.get(j["kind"], BLUE)
            ax.plot(*line.T, color=color, lw=2, zorder=1)
            ax.text(*line[20], "%s  %s" % (j["kind"], e.nice(j["value"], e.UNIT[j["kind"]]).replace("ohm", "Ω").replace(" u", " µ")), color=color, ha="center", va="center", fontsize=10,
                    bbox=dict(boxstyle="round,pad=.25", fc="white", ec=color, lw=1), zorder=2)
    ax.scatter(*x.T, s=260, color=INK, zorder=3)
    for p, n in zip(x, nodes): ax.text(*p, n, color="white", ha="center", va="center", zorder=4, fontsize=10)
    ax.set_aspect("equal");  ax.margins(.12);  ax.axis("off")
    ax.set_title("The circuit: capacitors and coils blue, resistors orange, source grey", fontsize=10, loc="left")
    return done(fig, show)


def draw_time_step(net, h, N, finer=32, show=True):
    """accumulated heat with the chosen step and with a much shorter one"""
    a, b = [100 * net.nodal(s, n).cumsum(0) / net.energy for s, n in ((h, N), (h / finer, N * finer))]
    fig, axes = plt.subplots(1, len(net.resistors), figsize=(3.1 * len(net.resistors) + .6, 2.7), squeeze=False, layout="constrained")
    for k, (ax, j) in enumerate(zip(axes[0], net.resistors)):
        ax.plot(h / finer * np.arange(1, N * finer + 1), b[:, k], color=GREY, lw=2, label="step %d times shorter" % finer)
        ax.plot(h * np.arange(1, N + 1), a[:, k], "o", color=BLUE, ms=4, label="chosen step")
        ax.set_title(j["name"], fontsize=10, loc="left");  ax.set_xlabel("time, s");  ax.set_ylim(0)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 3))
    axes[0, 0].set_ylabel("heat so far, % of the energy");  axes[0, 0].legend(frameon=False, fontsize=8)
    return done(fig, show)


def draw_matrix(S, names, show=True):
    fig, ax = plt.subplots(figsize=(.72 * len(names) + 1.6, .55 * len(names) + 1.2))
    ax.imshow(np.sign(S) * abs(S) ** .5, cmap="RdBu", vmin=-1.6, vmax=1.6, aspect="auto")
    for i, k in np.ndindex(S.shape): ax.text(k, i, "%.2f" % (S[i, k] + 0.0) if abs(S[i, k]) >= .005 else "0", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right");  ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("arriving wave");  ax.set_ylabel("leaving wave");  ax.spines[:].set_visible(False);  ax.tick_params(length=0)
    return done(fig, show)


def wilson(k, n):
    """ends of the error bar for k clicks in n shots (Wilson interval, one standard error). It also holds for very few clicks: none give a bar from 0 to about one click"""
    p = np.asarray(k) / n
    middle, half = (p + 1 / (2 * n)) / (1 + 1 / n), np.sqrt(p * (1 - p) / n + 1 / (4 * n * n)) / (1 + 1 / n)
    return np.maximum(middle - half, 0), middle + half


def draw_heat(heat, exact, shots, scale="own", show=True):
    """grey: nodal method; blue: shots with their error bars (heat=None: no shots yet, only the grey). scale: own (each panel its own), same (one for all), log (one for all, logarithmic)"""
    if scale not in ("own", "same", "log"): raise ValueError('SCALE has to be "own", "same" or "log"')
    fig, axes = plt.subplots(1, len(heat or exact), figsize=(3.1 * len(heat or exact) + .6, 2.9), squeeze=False, layout="constrained", sharey=scale != "own")
    floor = 100 * .2 / shots                                                   # lower end of the logarithmic scale: a fifth of a click
    for ax, name in zip(axes[0], heat or exact):
        e_ = 100 * np.array(exact[name][:len(heat[name])] if heat else exact[name]);  n = np.arange(1, len(e_) + 1)
        if scale == "log": ax.plot(n[e_ > floor], e_[e_ > floor], "_", color="#a3a29b", ms=9, mew=3.5, label="nodal method")
        else: ax.bar(n, e_, color="#c9c8c2", width=.75, label="nodal method")
        if heat:
            k = np.array(heat[name]);  low, high = [100 * x for x in wilson(k, shots)]
            ax.vlines(n, np.maximum(low, floor) if scale == "log" else low, high, color=BLUE, lw=1.2)
            some = k > 0 if scale == "log" else k >= 0
            ax.plot(n[some], 100 * k[some] / shots, "o", color=BLUE, ms=4, label="shots")
        ax.set_title(name, fontsize=10, loc="left");  ax.set_xlabel("time step")
        if scale == "log": ax.set_yscale("log")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    for ax in axes[0]: ax.set_ylim(floor if scale == "log" else 0)              # after all panels are drawn, so that a common scale holds them all
    axes[0, 0].set_ylabel("heat in the step, % of the energy")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper right", ncols=2, frameon=False, fontsize=8)
    return done(fig, show)


def draw_linked(r, show=True):
    """a surge from linked blocks: voltages of the capacitors and heat so far, at the links. Lines: exact, step by step; symbols: linked blocks with one standard error; crosses: the same in one long circuit"""
    t, fine = r["T"] * r["h"] * np.arange(r["times"] + 1), r["h"] * np.arange(r["T"] * r["times"] + 1);  fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3), layout="constrained")
    colors, marks = (BLUE, ORANGE, "#1c8a5f", "#7a4fc0", GREY), "os^Dv"
    zero = lambda x: 100 * np.vstack([np.zeros(x.shape[1]), x])
    heat, error, exact = zero(r["heat"]), zero(r["heat_error"]), zero(r["every_step"]["heat"])
    panels = ([(n, r["volts"][n], r["volts_error"][n], r["every_step"]["volts"][n]) for n in r["volts"]], [(n, heat[:, k], error[:, k], exact[:, k]) for k, n in enumerate(r["resistors"])])
    for ax, rows, title in zip(axes, panels, ("voltage of the capacitors, V", "heat so far, % of the energy")):
        for k, (name, value, sd, line) in enumerate(rows):
            c = colors[k % 5];  ax.plot(fine, line, color=c, lw=1.2, alpha=.6);  ax.errorbar(t, value, sd, fmt=marks[k % 5], color=c, ms=5, lw=1.2, label=name)
            if r["one"] and ax is axes[1]: ax.plot(t[1:], 100 * r["one"]["heat"][:, k], "x", color=c, ms=7, mew=1.6)
        ax.set_title(title, fontsize=10, loc="left");  ax.set_xlabel("time, s");  ax.legend(frameon=False, fontsize=8);  ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 3))
    fig.suptitle("Lines: exact, step by step. Symbols: linked blocks, at the links." + (" Crosses: one long circuit, which gives no voltages" if r["one"] else ""), fontsize=9, x=.01, ha="left")
    return done(fig, show)
