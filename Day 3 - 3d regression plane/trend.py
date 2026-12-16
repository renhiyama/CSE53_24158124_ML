import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

df = pd.read_csv("trend.csv")

A = np.column_stack([np.ones(len(df)), df["x1"].to_numpy(), df["x2"].to_numpy()])
w, *_ = np.linalg.lstsq(A, df["y"].to_numpy(), rcond=None)
w0, w1, w2 = w

x1_grid = np.linspace(df["x1"].min(), df["x1"].max(), 20)
x2_grid = np.linspace(df["x2"].min(), df["x2"].max(), 20)
X1, X2 = np.meshgrid(x1_grid, x2_grid)
Y_plane = w0 + w1 * X1 + w2 * X2

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
ax.scatter(df["x1"], df["x2"], df["y"], color="tab:blue", s=60, label="data points", zorder=3)
ax.plot_surface(X1, X2, Y_plane, alpha=0.4, color="tab:red", edgecolor="none")

ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_zlabel("y")
ax.set_title(f"Regression Plane: y = {w0:.2f} + {w1:.2f}x1 + {w2:.2f}x2")
ax.legend()

plt.tight_layout()
plt.savefig("trend.png", dpi=150)
plt.show()
