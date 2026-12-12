
"""Plot Q-Learning vs REINFORCE convergence."""

import json
from pathlib import Path
import matplotlib.pyplot as plt


artifacts = Path("artifacts")

with open(artifacts / "q_learning_results.json", encoding="utf-8") as f:
    q_data = json.load(f)

with open(artifacts / "reinforce_state_baseline_results.json", encoding="utf-8") as f:
    r_data = json.load(f)

q_returns = [item["return"] for item in q_data["convergence"]]
r_returns = [item["return"] for item in r_data["convergence"]]

if len(q_returns) != len(r_returns):
    raise ValueError("Different episode counts.")

def moving_average(values, window=50):
    averages = []
    for i in range(len(values)):
        if i + 1 < window:
            averages.append(None)
        else:
            section = values[i - window + 1:i + 1]
            averages.append(sum(section) / window)
    return averages

window = 50

q_average = moving_average(q_returns, window)
r_average = moving_average(r_returns, window)

episodes = list(range(1, len(q_returns) + 1))

plt.figure(figsize=(12, 6))

plt.plot(
    episodes,
    q_average,
    label="Q-Learning (50-episode moving average)"
)

plt.plot(
    episodes,
    r_average,
    label="REINFORCE (50-episode moving average)"
)

plt.xlabel("Training Episode")
plt.ylabel("Average Episode Return")
plt.title("Convergence Comparison: Q-Learning vs REINFORCE")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

output = artifacts / "convergence_comparison.png"
plt.savefig(output, dpi=300)
plt.show()

print(f"Saved convergence plot: {output}")
