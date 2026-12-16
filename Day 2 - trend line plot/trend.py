import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("trend.csv")
slope, intercept = np.polyfit(df["year"], df["value"], 1)
x_line = np.linspace(df["year"].min(), df["year"].max(), 100)
y_line = slope * x_line + intercept

plt.figure(figsize=(8, 5))
plt.scatter(df["year"], df["value"], color="tab:blue", zorder=3, label="data points")
plt.plot(x_line, y_line, color="tab:red", linewidth=2, label=f"regression (slope={slope:.1f})")
plt.title("Trend 1950-1957")
plt.xlabel("Year")
plt.ylabel("Value")
plt.grid(True, linestyle="--", alpha=0.4)
plt.xticks(df["year"])
plt.tight_layout()
plt.savefig("trend.png", dpi=150)
plt.show()
