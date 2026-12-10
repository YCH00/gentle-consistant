"""Publication panels and per-model t-SNE from all 400 representations."""
import inspect

import numpy as np

from encoder_crossover.analysis import table
from encoder_crossover.storage import STYLES, atomic, write

from .reuse import PAIRS


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save(plt, fig, path):
    fig.tight_layout()
    atomic(path, lambda f: fig.savefig(f, format="png", dpi=180), replace=True)
    plt.close(fig)


def control_figure(out, rows, methods):
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, side, style in zip(axes, "LH", "SF"):
        other = "F" if style == "S" else "S"
        for i, m in enumerate(methods):
            r = sorted((x for x in rows if x["method"] == m), key=lambda x: x["training_seed"])
            if not r:
                continue
            color = f"C{i%10}"
            values = np.array([[x["J_" + side + style], x["J_" + side + other]] for x in r])
            for v in values:
                ax.plot([0, 1], v, "o-", color=color, alpha=0.22, lw=0.8, ms=3)
            ax.plot([0, 1], values.mean(axis=0), "o-", color=color, label=m, lw=2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Matched " + style, "Mismatched " + other])
        ax.set_title("Lower goal" if side == "L" else "Higher goal")
        ax.grid(axis="y", alpha=0.24)
    axes[0].set_ylabel("Undiscounted episode return")
    if rows:
        axes[1].legend()
    save(plt, fig, out / "control_matched_to_mismatched.png")


def projection(out, label, stack, speeds, embedding_rows):
    import sklearn
    from sklearn.manifold import TSNE
    from threadpoolctl import threadpool_limits

    goals = [g for pair in PAIRS for g in pair]
    method, seed = label["method"], label["training_seed"]
    folder = out / "tsne" / method / ("seed%d" % seed)
    inputs = stack.reshape(400, -1)
    settings = dict(n_components=2, perplexity=30, init="pca", learning_rate=200.0, random_state=0)
    iterations = "max_iter" if "max_iter" in inspect.signature(TSNE).parameters else "n_iter"
    degenerate = bool(np.all(inputs == inputs[0]))
    adapter = "constant vectors; all plotted at origin" if degenerate else "none"
    if inputs.shape[1] == 1:
        inputs = np.column_stack([inputs, np.zeros(len(inputs))])
        if not degenerate:
            adapter = "zero padding for two-component PCA; original distances preserved"
    if degenerate:
        xy = np.zeros((400, 2))
    else:
        with threadpool_limits(limits=1):
            xy = TSNE(**settings, **{iterations: 1000}).fit_transform(inputs)
    index = {
        (r["task"], r["b"], r["k"]): r
        for r in embedding_rows
        if (r["method"], r["training_seed"]) == (method, seed)
    }
    coords = []
    for j, (g, b, k) in enumerate((g, b, k) for g in goals for b in STYLES for k in range(20)):
        coords.append(
            dict(
                label,
                task=g,
                target_speed=speeds[g],
                b=b,
                block=k,
                sample_id=f"{g}:{b}:{k}",
                context_hash=index[g, b, k]["context_hash"],
                x=float(xy[j, 0]),
                y=float(xy[j, 1]),
            )
        )
    table(folder / "coordinates.csv", coords)
    write(
        folder / "projection.json",
        dict(
            label,
            **settings,
            iterations=1000,
            samples=400,
            sklearn_version=sklearn.__version__,
            input_adapter=adapter,
        ),
        replace=True,
    )
    for selected, name in [(goals, "all_tasks"), (list(PAIRS[2]), "P3")]:
        plt = pyplot()
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for g in selected:
            data = xy.reshape(10, 2, 20, 2)[goals.index(g)]
            color = f"C{goals.index(g)}"
            ax.plot(data[:, :, 0], data[:, :, 1], color=color, alpha=0.16, lw=0.7)
            for b, marker, points in zip("SF", ("o", "^"), data):
                ax.scatter(
                    *points.T, s=21, marker=marker, color=color, alpha=0.72, label=f"{speeds[g]:.3f} ({b})"
                )
        ax.set_title(f"{method}, seed {seed}, {name}")
        ax.set(xlabel="t-SNE 1", ylabel="t-SNE 2")
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1, 0.5),
            fontsize="x-small",
            ncol=2 if len(selected) > 2 else 1,
        )
        save(plt, fig, folder / (name + ".png"))
