import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("trend.csv")
x = df["x"].to_numpy(dtype=float)
y = df["y"].to_numpy(dtype=float)
m = len(x)

w0, w1 = 0.0, 0.0
alpha = 0.1
iterations = 10

x_line = np.linspace(x.min(), x.max(), 100)

for i in range(1, iterations + 1):
    pred = w0 + w1 * x
    error = pred - y
    dw0 = (1 / m) * np.sum(error)
    dw1 = (1 / m) * np.sum(error * x)
    w0 -= alpha * dw0
    w1 -= alpha * dw1

    y_line = w0 + w1 * x_line
    cost = np.mean(((w0 + w1 * x) - y) ** 2)

    plt.figure(figsize=(8, 5))
    plt.scatter(x, y, color="tab:blue", zorder=3, label="data points")
    plt.plot(x_line, y_line, color="tab:red", linewidth=2,
             label=f"iter {i}: w0={w0:.3f}, w1={w1:.3f}")
    plt.title(f"Gradient Descent - Iteration {i}/{iterations} (MSE={cost:.4f})")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"iteration_{i:02d}.png", dpi=150)
    plt.close()

plt.figure(figsize=(8, 5))
plt.scatter(x, y, color="tab:blue", zorder=3, label="data points")
plt.plot(x_line, w0 + w1 * x_line, color="tab:red", linewidth=2,
         label=f"final: w0={w0:.3f}, w1={w1:.3f}")
plt.title(f"Gradient Descent - Final ({iterations} iterations)")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.savefig("plot.png", dpi=150)
plt.close()

print(f"Final: w0={w0:.4f}, w1={w1:.4f}")
