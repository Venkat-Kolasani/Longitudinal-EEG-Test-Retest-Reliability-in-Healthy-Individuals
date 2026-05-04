import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

BANDS      = ["delta","theta","alpha1","alpha2","beta1","beta2","beta3","gamma"]
BAND_LABEL = ["Del","Th","A1","A2","B1","B2","B3","Gam"]
ROIS       = ["C","F","PO","T"]

# Paper Table 3 values
paper = {
    "C":  [0.88,0.96,0.92,0.93,0.94,0.95,0.95,0.90],
    "F":  [0.86,0.96,0.93,0.91,0.94,0.94,0.95,0.92],
    "PO": [0.84,0.95,0.92,0.92,0.95,0.95,0.96,0.93],
    "T":  [0.84,0.96,0.93,0.92,0.91,0.92,0.93,0.89],
}

df_icc = pd.read_csv("results/icc_rois_full.csv")
ours = {}
for roi in ROIS:
    row = df_icc[df_icc["roi"]==roi].set_index("band")
    ours[roi] = [float(row.loc[b,"ICC"]) for b in BANDS]

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("ICC(3,k) Replication vs Paper — Relative EEG Band Power\n"
             "ROI × Frequency Band", fontsize=14, fontweight='bold')

colors = {"ours": "#2196F3", "paper": "#FF9800"}
x = np.arange(len(BANDS))
w = 0.35

for ax, roi in zip(axes.flat, ROIS):
    ax.bar(x - w/2, paper[roi], w, label="Paper",
           color=colors["paper"], alpha=0.85, edgecolor='white')
    ax.bar(x + w/2, ours[roi],  w, label="Ours",
           color=colors["ours"],  alpha=0.85, edgecolor='white')
    ax.axhline(0.90, color='red', linestyle='--', linewidth=1.2,
               label='Clinical threshold (0.90)')
    ax.set_title(f"ROI: {roi}", fontweight='bold', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(BAND_LABEL)
    ax.set_ylim(0.7, 1.02)
    ax.set_ylabel("ICC(3,k)")
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)
    # Annotate mean
    ax.text(0.98, 0.03,
            f"Ours: {np.mean(ours[roi]):.3f}\nPaper: {np.mean(paper[roi]):.3f}",
            transform=ax.transAxes, ha='right', va='bottom',
            fontsize=8, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig("results/icc_replication_figure.png", dpi=150, bbox_inches='tight')
print("✅ Saved: results/icc_replication_figure.png")

# Also save summary table
summary = pd.DataFrame({
    "ROI": ROIS,
    "Mean_ICC_ours":  [round(np.mean(ours[r]),  3) for r in ROIS],
    "Mean_ICC_paper": [round(np.mean(paper[r]), 3) for r in ROIS],
    "Diff":           [round(np.mean(ours[r])-np.mean(paper[r]), 3) for r in ROIS],
})
print("\nSummary:")
print(summary.to_string(index=False))
