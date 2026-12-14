"""Export PNG convergence plots using the shared Phase 3 series summary."""

import argparse
import json
from pathlib import Path
from statistics import fmean

from haunted.comparison import SMOOTHING_WINDOW, moving_average


def _curves(method: dict, metric: str) -> list[list[float]]:
    series = list(method["plot_inputs"].values())
    if not series or any(run["metric"] != metric or not run["values"] for run in series):
        raise ValueError(f"{method['label']} is missing {metric} data.")
    return [run["values"] for run in series]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("pilot", "final"), default="pilot")
    parser.add_argument("--out", type=Path, help="output directory for the two PNGs")
    args = parser.parse_args()
    source = Path("experiments/results") / args.phase / "series_summary.json"
    out = args.out or (Path("artifacts") if args.phase == "pilot" else Path("artifacts/final"))
    try:
        summary = json.loads(source.read_text(encoding="utf-8"))
        if summary["phase"] != args.phase:
            raise ValueError(f"{source} has the wrong evaluation phase.")
        methods = summary["methods"]
        episode_runs = [
            (methods[name]["label"], _curves(methods[name], "episode_return"))
            for name in ("q_learning", "reinforce")
        ]
        residuals = _curves(methods["value_iteration"], "bellman_residual_by_sweep")[0]
    except (OSError, KeyError, ValueError) as error:
        parser.error(f"{error} Run the shared comparison report for {args.phase} first.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    phase = "Pilot" if args.phase == "pilot" else "Held-out evaluation"
    revision = summary["git_commit"][:12]
    caption = f"{phase} | {summary['map']['id']} | run records from {revision}"

    figure, ax = plt.subplots(figsize=(11, 5))
    for label, curves in episode_runs:
        common_length = min(map(len, curves))
        average = [fmean(run[i] for run in curves) for i in range(common_length)]
        smoothed = moving_average(average, SMOOTHING_WINDOW)
        ax.plot(range(1, len(smoothed) + 1), smoothed, label=f"{label} ({len(curves)} runs)")
        tail = max(1, common_length // 10)
        print(f"{label}: mean return over the final {tail} training episodes = {fmean(average[-tail:]):.2f}")
    ax.set(xlabel="Training episode", ylabel="Episode return",
           title=f"{caption}\nTraining return ({SMOOTHING_WINDOW}-episode moving average)")
    ax.legend()
    ax.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(out / "convergence_comparison.png", dpi=180)
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(1, len(residuals) + 1), residuals, marker="o", markersize=3)
    ax.set(xlabel="Bellman sweep", ylabel="Bellman residual",
           title=f"{caption}\nValue Iteration convergence")
    ax.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(out / "value_iteration_residual.png", dpi=180)
    plt.close(figure)
    print(f"Value Iteration: {len(residuals)} sweeps; final residual {residuals[-1]:.3g}.")


if __name__ == "__main__":
    main()
