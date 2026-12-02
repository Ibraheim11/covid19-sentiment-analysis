"""Aggregate development-only EDA; word counts are whitespace counts, not model tokens."""

from collections import Counter
from pathlib import Path

import pandas as pd

from .contracts import LABELS
from .data import RawDataset, DevelopmentRecord
from .labels import ORIGINAL_LABELS


def ordered_counts(values, labels) -> dict[str, int]:
    counter = Counter(value for value in values if value is not None and not pd.isna(value))
    return {label: counter[label] for label in labels}


def length_statistics(texts: list[str]) -> dict:
    def summary(values):
        series = pd.Series(values, dtype="float64")
        if len(series) == 0:
            return {"count": 0}
        result = {"count": len(series), "mean": float(series.mean()),
                  "std_sample": float(series.std(ddof=1)) if len(series) > 1 else None,
                  "min": int(series.min()), "max": int(series.max())}
        result.update({name: float(series.quantile(q, interpolation="linear")) for name, q in
                       (("p25", .25), ("median", .5), ("p75", .75), ("p95", .95), ("p99", .99))})
        return result
    return {"characters": summary([len(text) for text in texts]),
            "whitespace_words": summary([len(text.split()) for text in texts])}


def source_audit(dataset: RawDataset) -> dict:
    frame = dataset.frame
    # External label counts/content never enter development EDA or policy selection.
    result = {"source": dataset.source_metadata(), "shape": list(frame.shape),
              "dtypes": {str(k): str(v) for k, v in frame.dtypes.items()},
              "missing_by_column": {str(k): int(v) for k, v in frame.isna().sum().items()},
              "missing_selected_rows": int(frame[["OriginalTweet", "Sentiment"]].isna().any(axis=1).sum()),
              "empty_text_rows": int(frame.OriginalTweet.str.strip().eq("").sum()),
              "full_row_duplicate_excess": int(frame.duplicated().sum()),
              "exact_text_duplicate_excess": int(frame.duplicated(["OriginalTweet"]).sum())}
    if dataset.source_role == "development":
        result["exact_text_original_label_duplicate_excess"] = int(frame.duplicated(["OriginalTweet", "Sentiment"]).sum())
        observed = set(frame.Sentiment.dropna())
        original_order = ORIGINAL_LABELS + (("Irrelevant",) if "Irrelevant" in observed else ())
        result["original_class_counts"] = ordered_counts(frame.Sentiment, original_order)
        result["lengths"] = length_statistics(frame.OriginalTweet.dropna().tolist())
    return result


def aggregate_statistics(development: RawDataset, external: RawDataset,
                         prepared: list[DevelopmentRecord], result) -> dict:
    return {"schema_version": 1, "stage": "whitespace", "development": source_audit(development),
            "external_integrity": source_audit(external), "policy": result.diagnostics,
            "simplified_before_exclusions": ordered_counts((r.simple_label for r in prepared), LABELS),
            "simplified_valid_before_group_exclusions": ordered_counts(
                (r.simple_label for r in prepared if not r.invalid_reason), LABELS),
            "eligible_class_counts": ordered_counts((r.simple_label for r in result.eligible), LABELS),
            "eligible_lengths": length_statistics([r.raw_text for r in result.eligible]),
            "length_definition": "Python Unicode len(raw_text), including line endings; words=len(raw_text.split()); sample std ddof=1; quantiles linear",
            "external_labels_used_for_selection": False,
            "training_ready": False}


def create_figures(stats: dict, raw_texts: list[str], eligible_texts: list[str], folder: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    paths = []
    colors = ["#c44e52", "#74828f", "#238b78"]
    def save(fig, name):
        fig.tight_layout()
        path = folder / name
        fig.savefig(path, dpi=220, facecolor="white", metadata={"Software": "COVID-19 sentiment M2 EDA"})
        plt.close(fig)
        paths.append(path)
    for key, title, name in (("original_class_counts", "Original five-class development distribution", "class_original.png"),
                             ("simplified_before_exclusions", "Simplified development classes before exclusions", "class_simplified.png")):
        counts = stats["development"][key] if key == "original_class_counts" else stats[key]
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar([label.replace(" ", "\n") for label in counts], list(counts.values()),
                      color=[colors[0] if "Negative" in label else colors[2] if "Positive" in label else colors[1]
                             for label in counts])
        ax.bar_label(bars, fmt="%d", padding=4)
        ax.set(title=f"{title}\nN = {sum(counts.values()):,}", xlabel="Sentiment class", ylabel="Development records")
        ax.set_ylim(0, max(counts.values(), default=1) * 1.15)
        save(fig, name)
    fig, ax = plt.subplots(figsize=(10, 6))
    positions = np.arange(3)
    before, after = stats["simplified_before_exclusions"], stats["eligible_class_counts"]
    for delta, counts, label, color in ((-.2, before, "Before exclusions", "#74828f"),
                                       (.2, after, "Whitespace eligible", "#238b78")):
        bars = ax.bar(positions + delta, [counts[k] for k in LABELS], .4, label=label, color=color)
        ax.bar_label(bars, fmt="%d", padding=4 if delta < 0 else 20, fontsize=9)
    ax.set(xticks=positions, xticklabels=LABELS, xlabel="Sentiment class", ylabel="Development records",
           title="Class distribution before and after whitespace exclusions")
    ax.set_ylim(0, max(before.values(), default=1) * 1.2)
    ax.legend(loc="upper left", ncol=2)
    save(fig, "class_exclusions.png")
    for name, measure, xlabel in (("character_lengths.png", len, "Raw tweet length (Unicode characters)"),
                                   ("word_counts.png", lambda text: len(text.split()), "Raw tweet length (whitespace-separated words)")):
        raw = [measure(text) for text in raw_texts]
        eligible = [measure(text) for text in eligible_texts]
        fig, ax = plt.subplots(figsize=(10, 6))
        bins = np.linspace(0, max(raw + eligible, default=1) + 1, 41)
        ax.hist(raw, bins=bins, histtype="step", linewidth=2, label=f"Original development (N={len(raw):,})", color="#74828f")
        ax.hist(eligible, bins=bins, alpha=.45, label=f"Whitespace eligible (N={len(eligible):,})", color="#238b78")
        ax.set(xlabel=xlabel, ylabel="Development records", title="Development tweet length distribution")
        ax.legend()
        save(fig, name)
    return paths
