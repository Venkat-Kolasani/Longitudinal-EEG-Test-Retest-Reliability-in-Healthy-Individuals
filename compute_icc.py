"""
Compute ICC(C,k) — equivalent to paper's ICC(3,k) — for relative band power.
Replicates Tables 2 & 3 of the paper.
"""
import pandas as pd
import pingouin as pg
from statsmodels.stats.multitest import multipletests
import numpy as np
import warnings
warnings.filterwarnings("ignore")

BANDS      = ["delta","theta","alpha1","alpha2","beta1","beta2","beta3","gamma"]
BAND_LABEL = ["Del",  "Th",   "A1",    "A2",    "B1",   "B2",   "B3",   "Gam"]

df = pd.read_csv("results/power_rois.csv")
print(f"Loaded: {df.shape[0]} rows | "
      f"{df['subject'].nunique()} subjects | "
      f"sessions: {sorted(df['session'].unique())}")

# Map sessions to numeric rater IDs
session_map = {"ses-V0":0,"ses-V1":1,"ses-V2":2,"ses-V3":3,"ses-V4":3}
df["session_num"] = df["session"].map(session_map)

results = []
for roi in sorted(df["roi"].unique()):
    df_roi = df[df["roi"] == roi]
    for band in BANDS:
        tmp = df_roi[["subject","session_num",band]].dropna()
        # Keep only subjects with >=2 sessions
        counts = tmp.groupby("subject")["session_num"].count()
        valid  = counts[counts >= 2].index
        tmp    = tmp[tmp["subject"].isin(valid)]
        if tmp["session_num"].nunique() < 2 or len(tmp) < 6:
            print(f"  ⚠️  Skipping {roi} {band}: only {len(tmp)} rows")
            continue
        try:
            icc_df = pg.intraclass_corr(
                data=tmp,
                targets="subject",
                raters="session_num",
                ratings=band,
                nan_policy="omit"
            ).set_index("Type")
            # ICC(C,k) = consistency, multiple raters = paper's ICC(3,k)
            row = icc_df.loc["ICC(C,k)"]
            ci  = row["CI95"]
            results.append({
                "roi"      : roi,
                "band"     : band,
                "ICC"      : round(float(row["ICC"]),  3),
                "CI95_low" : round(float(ci[0]),       3),
                "CI95_high": round(float(ci[1]),       3),
                "pval"     : float(row["pval"]),
                "n_subj"   : int(tmp["subject"].nunique()),
            })
        except Exception as e:
            print(f"  ❌ {roi} {band}: {e}")

df_icc = pd.DataFrame(results)
if df_icc.empty:
    print("ERROR: No ICC results computed. Check power_rois.csv.")
    exit(1)

# FDR correction
_, pvals_fdr, _, _ = multipletests(df_icc["pval"], method="fdr_bh")
df_icc["pval_fdr"] = pvals_fdr
df_icc["sig_fdr"]  = pvals_fdr < 0.05

# ── Paper-style Table 3 ───────────────────────────────────────────────────────
pivot = df_icc.pivot_table(
    index="roi", columns="band", values="ICC"
)[BANDS].reindex(["C","F","PO","T"])
pivot.columns = BAND_LABEL

print("\n" + "="*65)
print("  TABLE 3 REPLICATION — ICC(C,k) for ROIs × Frequency Bands")
print("  (paper uses ICC(3,k) = consistency, multiple raters)")
print("="*65)
print(pivot.round(3).to_string())

print("\n--- Summary ---")
print(f"Our mean ICC  : {df_icc['ICC'].mean():.3f} ± {df_icc['ICC'].std():.3f}")
print(f"Paper reports : 0.92 ± 0.03")
print(f"Our min  ICC  : {df_icc['ICC'].min():.3f}  (paper min ~0.84)")
print(f"All FDR-sig   : {df_icc['sig_fdr'].all()} (paper: all p < 0.05)")
print(f"N subjects    : {df['subject'].nunique()} (paper: 43)")

# Per-band summary
print("\n--- ICC by band (averaged across ROIs) ---")
band_avg = df_icc.groupby("band")["ICC"].agg(["mean","std"]).reindex(BANDS)
band_avg.index = BAND_LABEL
print(band_avg.round(3).to_string())

# Per-ROI summary
print("\n--- ICC by ROI (averaged across bands) ---")
roi_avg = df_icc.groupby("roi")["ICC"].agg(["mean","std"])
print(roi_avg.round(3).to_string())

# Save
df_icc.to_csv("results/icc_rois_full.csv", index=False)
pivot.to_csv("results/icc_table3_replication.csv")
print("\n✅ results/icc_rois_full.csv")
print("✅ results/icc_table3_replication.csv")
