"""Generate publication charts from saved evidence using CPU-only matplotlib."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "charts"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "svg.fonttype": "none", "svg.hashsalt": "brieflock"})
COLORS = ["#74869b", "#087e8b"]


def paired(filename, title, labels, before, after, legend, note):
    fig, ax = plt.subplots(figsize=(10, 5.4), layout="constrained")
    positions = list(range(len(labels)))
    for delta, values, color, name in zip([-.19, .19], [before, after], COLORS, legend):
        bars = ax.bar([p + delta for p in positions], values, width=.36, color=color, label=name)
        ax.bar_label(bars, labels=[f"{v:.2f}%" for v in values], padding=5, fontsize=10)
    ax.set_xticks(positions, labels)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Percent")
    ax.set_title(title, loc="left", weight="bold", pad=18)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -.12), ncol=2)
    ax.grid(axis="y", alpha=.15)
    ax.set_axisbelow(True)
    fig.text(.02, -.04, note, fontsize=9, color="#35465c", wrap=True)
    for suffix in ["svg", "png"]:
        fig.savefig(OUT / f"{filename}.{suffix}", dpi=180, bbox_inches="tight", metadata={"Date": None} if suffix == "svg" else {})
    plt.close(fig)


def main():
    spec = json.loads((ROOT / "evaluation_v2/benchmark_results.json").read_text())["metrics"]
    a, b = spec["base_prompted"], spec["brieflock_prompted"]
    keys = ["end_to_end_status_accuracy_pct", "macro_f1_pct", "requirement_coverage_pct", "quote_grounding_pct"]
    paired("specialist_diagnostic", "Specialist adaptation: matched prompt, diagnostic evaluation",
           ["End-to-end\naccuracy", "Macro-F1", "Requirement\ncoverage", "Verbatim quote\ngrounding"],
           [a[k] for k in keys], [b[k] for k in keys], ["Strongly prompted base", "BriefLock-4B + same prompt"],
           "47 synthetic cases / 243 requirements. Gold labels unreviewed; holdout unverified. Quote presence does not prove relevance.")
    fb = json.loads((ROOT / "feedback_improvement/adaptation_before_after.json").read_text())
    a, b = fb["before_zero_shot"], fb["after_contextual_feedback"]
    keys = ["end_to_end_accuracy_pct", "macro_f1_pct", "missing_info_recall_pct"]
    paired("feedback_context", "Contextual feedback: separate small adaptive experiment",
           ["End-to-end accuracy", "Macro-F1", "Missing-information recall"],
           [a[k] for k in keys], [b[k] for k in keys], ["Before: zero-shot", "After: four curated corrections"],
           "3 cases / 15 requirements; missing-info support = 2. Includes output recovery and retries. No model-weight update demonstrated.")
    provenance = json.loads((ROOT.parent / "docs/provenance/dataset_provenance.json").read_text())
    counts = [provenance["original"]["rows"], provenance["augmented"]["rows"]]
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    bars = ax.bar(["Original synthetic corpus", "Adaption augmented corpus"], counts, color=COLORS, width=.55)
    ax.bar_label(bars, labels=[f"{v:,}" for v in counts], padding=6)
    ax.set_ylim(0, 22500)
    ax.set_ylabel("Examples")
    ax.set_title("Dataset development: 1,001 → 19,701 examples", loc="left", weight="bold")
    ax.grid(axis="y", alpha=.15)
    ax.set_axisbelow(True)
    fig.text(.02, -.04, "Source: saved Adaption dataset listing; original file independently counted. Augmented rows unavailable for recount.", fontsize=9)
    for suffix in ["svg", "png"]:
        fig.savefig(OUT / f"dataset_expansion.{suffix}", dpi=180, bbox_inches="tight", metadata={"Date": None} if suffix == "svg" else {})
    plt.close(fig)
    print("Wrote three comparison charts (SVG and PNG) from archived numerical evidence.")


if __name__ == "__main__":
    main()
