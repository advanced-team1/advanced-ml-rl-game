
"""Compare Q-Learning, REINFORCE, and Value Iteration convergence."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


ARTIFACTS = Path("artifacts")
ARTIFACTS.mkdir(parents=True, exist_ok=True)

MOVING_AVERAGE_WINDOW = 50


def load_json(candidates, required=True):
    """Load the first available JSON file."""
    for filename in candidates:
        path = ARTIFACTS / filename

        if path.exists():
            with path.open(encoding="utf-8") as file:
                data = json.load(file)

            print(f"Loaded: {filename}")
            return data

    if required:
        raise FileNotFoundError(
            f"Could not find any of these files: {candidates}"
        )

    return None


def moving_average(values, window=50):
    """Calculate moving average using a rolling window."""
    if not values:
        raise ValueError("Cannot calculate moving average from empty data.")

    averages = []

    for i in range(len(values)):
        start = max(0, i - window + 1)
        section = values[start:i + 1]
        averages.append(sum(section) / len(section))

    return averages


def extract_returns(data, algorithm_name):
    """Extract episode returns from training results."""
    convergence = data.get("convergence", [])

    if not convergence:
        raise ValueError(
            f"{algorithm_name} convergence data is empty."
        )

    returns = []

    for item in convergence:
        if "return" in item:
            value = item["return"]
        elif "value" in item:
            # Some training files store episode returns under 'value'.
            value = item["value"]
        else:
            raise ValueError(
                f"Missing episode return in {algorithm_name} results."
            )

        if not isinstance(value, (int, float)):
            raise ValueError(
                f"Invalid episode return in {algorithm_name} results."
            )

        returns.append(float(value))

    return returns


def load_value_iteration():
    """Load Value Iteration results, including alternative filenames."""
    data = load_json(
        ["value_iteration_results.json"],
        required=False,
    )

    if data is not None:
        return data

    # Search other JSON files if the expected filename is unavailable.
    for path in ARTIFACTS.glob("*.json"):
        with path.open(encoding="utf-8") as file:
            candidate = json.load(file)

        if candidate.get("convergence_metric") == "bellman_residual":
            print(f"Loaded Value Iteration: {path.name}")
            return candidate

    raise FileNotFoundError(
        "Value Iteration results not found. Run Value Iteration first."
    )


# --------------------------------------------------
# 1. Load experiment results
# --------------------------------------------------

q_data = load_json([
    "q_learning_training.json",
    "q_learning_results.json",
])

r_data = load_json([
    "reinforce_state_baseline_results.json",
    "reinforce_results.json",
    "reinforce_training.json",
])

vi_data = load_value_iteration()


# --------------------------------------------------
# 2. Extract convergence data
# --------------------------------------------------

q_returns = extract_returns(q_data, "Q-Learning")
r_returns = extract_returns(r_data, "REINFORCE")

vi_convergence = vi_data.get("convergence", [])

if not vi_convergence:
    raise ValueError("Value Iteration convergence data is empty.")

vi_residuals = [
    float(item["value"])
    for item in vi_convergence
]

if any(value < 0 for value in vi_residuals):
    raise ValueError("Bellman residual cannot be negative.")

if any(
    not isinstance(item.get("value"), (int, float))
    for item in vi_convergence
):
    raise ValueError("Invalid Bellman residual values.")

sweeps = [
    item.get("index", i + 1)
    for i, item in enumerate(vi_convergence)
]


# --------------------------------------------------
# 3. Plot Q-Learning vs REINFORCE
# --------------------------------------------------

q_average = moving_average(q_returns, MOVING_AVERAGE_WINDOW)
r_average = moving_average(r_returns, MOVING_AVERAGE_WINDOW)

plt.figure(figsize=(12, 6))

plt.plot(
    range(1, len(q_average) + 1),
    q_average,
    label="Q-Learning (Moving Average)",
)

plt.plot(
    range(1, len(r_average) + 1),
    r_average,
    label="REINFORCE (Moving Average)",
)

plt.xlabel("Training Episode")
plt.ylabel("Average Episode Return")
plt.title("Q-Learning vs REINFORCE Convergence")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    ARTIFACTS / "convergence_comparison.png",
    dpi=300,
)

plt.show()
plt.close()


# --------------------------------------------------
# 4. Plot Value Iteration Bellman Residual
# --------------------------------------------------

plt.figure(figsize=(12, 6))

plt.plot(
    sweeps,
    vi_residuals,
    marker="o",
    label="Value Iteration Bellman Residual",
)

plt.xlabel("Sweep")
plt.ylabel("Bellman Residual")
plt.title("Value Iteration Convergence")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    ARTIFACTS / "value_iteration_residual.png",
    dpi=300,
)

plt.show()
plt.close()


# --------------------------------------------------
# 5. Analyze and print results
# --------------------------------------------------

def average_last_10_percent(values):
    """Calculate the average of the final 10% of episodes."""
    count = max(1, len(values) // 10)
    return sum(values[-count:]) / count


q_final_average = average_last_10_percent(q_returns)
r_final_average = average_last_10_percent(r_returns)

hyperparameters = vi_data.get("hyperparameters", {})
tolerance = hyperparameters.get("tolerance")

final_residual = vi_residuals[-1]

if tolerance is not None:
    converged = final_residual <= tolerance
else:
    converged = vi_data.get("converged")

print("\n========== CONVERGENCE ANALYSIS ==========")

print("\nQ-Learning:")
print(f"Episodes: {len(q_returns)}")
print(f"Average return in final 10%: {q_final_average:.4f}")

print("\nREINFORCE:")
print(f"Episodes: {len(r_returns)}")
print(f"Average return in final 10%: {r_final_average:.4f}")

print("\nValue Iteration:")
print(f"Total sweeps: {len(vi_residuals)}")
print(f"Final Bellman residual: {final_residual:.8f}")
print(f"Tolerance: {tolerance}")

if converged is not None:
    print(f"Converged: {converged}")

print("\n========== COMPARISON ==========")

if q_final_average > r_final_average:
    print("Q-Learning achieved the higher final average reward.")
elif r_final_average > q_final_average:
    print("REINFORCE achieved the higher final average reward.")
else:
    print("Both algorithms achieved the same final average reward.")

print(
    "\nNote: Reward comparison does not measure "
    "Value Iteration convergence."
)

print("\nPlots saved successfully:")
print("- artifacts/convergence_comparison.png")
print("- artifacts/value_iteration_residual.png")
