import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv('paimon_moe_pity_distribution.csv')
pity_cols = [f'Pity_{i}' for i in range(1, 91)]

total_by_pity = df[pity_cols].sum()

plt.figure(figsize=(12, 5))
plt.bar(range(1, 91), total_by_pity)

plt.xlabel('Pity Count (1 to 90)')
plt.ylabel('Total 5-Star Pulls')
plt.title('Genshin Impact 5-Star Pity Distribution (All Banners Combined)')
plt.xticks(range(0, 95, 5))
plt.tight_layout()
plt.savefig("plot.png")
