"""Turn saved test-set predictions into a comparison report with figures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .errors import agreement_table, confident_mistakes, slice_table
from .metrics import evaluate, format_pct, mcnemar

DISPLAY = {"tfidf-logreg": "TF-IDF + LogReg", "bilstm": "BiLSTM", "distilbert": "DistilBERT"}
ORDER = ["tfidf-logreg", "bilstm", "distilbert"]


def save_predictions(
    results_dir: str | Path, name: str, texts, labels, probs, info: dict, split_summary: dict
) -> Path:
    out = Path(results_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "predictions.npz",
        labels=np.asarray(labels),
        probs=np.asarray(probs, dtype=np.float32),
    )
    metrics = evaluate(labels, probs)
    (out / "metrics.json").write_text(
        json.dumps(
            {"model": name, "metrics": metrics, "train_info": info, "data": split_summary},
            indent=2,
            default=float,
        ),
        encoding="utf-8",
    )
    return out


def load_results(results_dir: str | Path) -> dict[str, dict]:
    res = {}
    for name in ORDER:
        d = Path(results_dir) / name
        if (d / "predictions.npz").exists():
            npz = np.load(d / "predictions.npz")
            meta = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            res[name] = {"labels": npz["labels"], "probs": npz["probs"], **meta}
    return res


def _figures(res: dict, preds: dict, slices: pd.DataFrame, fig_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []

    # Confusion matrices, one panel per model, greyscale.
    fig, axes = plt.subplots(1, len(res), figsize=(3.4 * len(res), 3.2), squeeze=False)
    for ax, (name, r) in zip(axes[0], res.items(), strict=True):
        cm = np.asarray(r["metrics"]["confusion_matrix"])
        ax.imshow(cm, cmap="Greys", vmin=0)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(
                j,
                i,
                f"{v:,}",
                ha="center",
                va="center",
                color="white" if v > cm.max() / 2 else "black",
            )
        ax.set_xticks([0, 1], ["neg", "pos"])
        ax.set_yticks([0, 1], ["neg", "pos"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(DISPLAY.get(name, name))
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrices.png", dpi=160)
    plt.close(fig)
    made.append("confusion_matrices.png")

    # Reliability diagram.
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.plot([0, 1], [0, 1], ls=":", c="grey", lw=1)
    for (name, r), marker in zip(res.items(), "osD", strict=False):
        rel = r["metrics"]["reliability"]
        ax.plot(
            rel["mean_predicted"],
            rel["fraction_positive"],
            marker=marker,
            ms=4,
            label=f"{DISPLAY.get(name, name)} (ECE {r['metrics']['ece']:.3f})",
        )
    ax.set_xlabel("predicted probability of positive")
    ax.set_ylabel("observed share positive")
    ax.set_title("Calibration on the test set")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "reliability.png", dpi=160)
    plt.close(fig)
    made.append("reliability.png")

    # Accuracy by review length.
    length = slices[slices["slice"].str.startswith("length")]
    if not length.empty:
        fig, ax = plt.subplots(figsize=(6, 3.4))
        x = np.arange(len(length))
        w = 0.8 / len(preds)
        for k, name in enumerate(preds):
            ax.bar(
                x + (k - (len(preds) - 1) / 2) * w,
                length[name] * 100,
                w,
                label=DISPLAY.get(name, name),
                color=str(0.25 + 0.25 * k),
                edgecolor="black",
                lw=0.4,
            )
        ax.set_xticks(x, [s.replace("length ", "").replace(" words", "") for s in length["slice"]])
        ax.set_xlabel("review length (words)")
        ax.set_ylabel("accuracy (%)")
        low = float(np.nanmin(length[list(preds)].to_numpy())) * 100
        ax.set_ylim(max(0, low - 5), 100)
        ax.legend(frameon=False, fontsize=8, ncols=len(preds))
        ax.set_title("Accuracy by review length")
        fig.tight_layout()
        fig.savefig(fig_dir / "accuracy_by_length.png", dpi=160)
        plt.close(fig)
        made.append("accuracy_by_length.png")
    return made


def build_report(results_dir: str | Path = "results", texts=None, figures: bool = True) -> Path:
    """Write ``summary.json`` and ``report.md`` (and figures) from saved predictions.

    ``texts`` (the test reviews, in the same order) enables the slice table and the list
    of confident mistakes.
    """
    results_dir = Path(results_dir)
    res = load_results(results_dir)
    if not res:
        raise FileNotFoundError(f"no predictions under {results_dir}; train a model first")
    labels = next(iter(res.values()))["labels"]
    for name, r in res.items():
        if not np.array_equal(r["labels"], labels):
            raise ValueError(f"{name} was evaluated on a different test set")
    preds = {n: (r["probs"] >= 0.5).astype(int) for n, r in res.items()}

    lines = ["# Results", ""]
    data = next(iter(res.values()))["data"]
    lines += [f"Test set: {data['test']['rows']:,} reviews (source: `{data['source']}`).", ""]
    lines += [
        "| Model | Accuracy (95% CI) | F1 | ROC AUC | ECE | Train time |",
        "|---|---|---|---|---|---|",
    ]
    summary = {}
    for name, r in res.items():
        m = r["metrics"]
        lo, hi = m["accuracy_ci95"]
        secs = r.get("train_info", {}).get("train_seconds")
        dev = r.get("train_info", {}).get("device", "cpu")
        t = f"{secs / 60:.1f} min ({dev})" if secs else "n/a"
        lines.append(
            f"| {DISPLAY.get(name, name)} | {format_pct(m['accuracy'])} "
            f"({format_pct(lo)} to {format_pct(hi)}) | {m['f1']:.4f} | "
            f"{m['roc_auc']:.4f} | {m['ece']:.4f} | {t} |"
        )
        summary[name] = {
            k: m[k]
            for k in (
                "accuracy",
                "accuracy_ci95",
                "precision",
                "recall",
                "f1",
                "macro_f1",
                "roc_auc",
                "ece",
                "confusion_matrix",
            )
        }
    lines.append("")

    names = list(res)
    if len(names) > 1:
        lines += [
            "## Paired significance (McNemar, exact)",
            "",
            "| A vs B | only A right | only B right | p-value |",
            "|---|---|---|---|",
        ]
        summary["mcnemar"] = {}
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                t = mcnemar(labels, preds[a], preds[b])
                summary["mcnemar"][f"{a} vs {b}"] = t
                lines.append(
                    f"| {DISPLAY[a]} vs {DISPLAY[b]} | {t['only_a_correct']:,} | "
                    f"{t['only_b_correct']:,} | {t['p_value']:.2g} |"
                )
        lines.append("")
        agree = agreement_table(labels, preds)
        lines += ["## Agreement", "", _md_table(agree, pct_cols=agree.columns[2:]), ""]

    slices = None
    if texts is not None:
        slices = slice_table(texts, labels, preds)
        lines += [
            "## Accuracy on hard slices",
            "",
            _md_table(slices.rename(columns=DISPLAY), pct_cols=[DISPLAY[n] for n in names]),
            "",
        ]
        best = max(names, key=lambda n: res[n]["metrics"]["accuracy"])
        mistakes = confident_mistakes(texts, labels, res[best]["probs"], k=5, max_chars=280)
        lines += [
            f"## Most confident mistakes of {DISPLAY[best]}",
            "",
            "Read these before trusting the numbers: several are sarcastic, mixed, or "
            "arguably mislabelled.",
            "",
        ]
        for _, row in mistakes.iterrows():
            lines.append(
                f"- **true {row['true']}, {100 * row['confidence']:.1f}% sure of the "
                f"opposite**: {row['review'].replace('|', '/')}"
            )
        lines.append("")

    if figures:
        made = _figures(
            res,
            preds,
            slices if slices is not None else pd.DataFrame(columns=["slice"]),
            results_dir / "figures",
        )
        lines += ["## Figures", ""] + [f"![{f}](figures/{f})" for f in made] + [""]

    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    out = results_dir / "report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _md_table(df: pd.DataFrame, pct_cols=()) -> str:
    pct_cols = set(pct_cols)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if c in pct_cols and isinstance(v, float):
                cells.append("" if np.isnan(v) else f"{100 * v:.2f}%")
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{v:,}")
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep, *rows])
