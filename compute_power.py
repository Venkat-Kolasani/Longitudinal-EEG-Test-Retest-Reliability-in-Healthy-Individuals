"""
Compute relative band power from preprocessed huber-normalized epochs.
Replicates paper Section 3.3 — multitaper spectral analysis.
"""
import os, glob, warnings
import numpy as np
import pandas as pd
import mne
from mne.time_frequency import psd_array_multitaper

warnings.filterwarnings("ignore")

DERIV_DIR = os.path.expanduser("~/ds007176-download/derivatives/sovaharmony")
OUT_DIR   = os.path.expanduser("~/eeg_replication/results")
os.makedirs(OUT_DIR, exist_ok=True)

# Paper Section 3.3 frequency bands
BANDS = {
    "delta" : (1.5,  6.0),
    "theta" : (6.0,  8.5),
    "alpha1": (8.5,  10.5),
    "alpha2": (10.5, 12.5),
    "beta1" : (12.5, 18.5),
    "beta2" : (18.5, 21.0),
    "beta3" : (21.0, 30.0),
    "gamma" : (30.0, 45.0),
}

# ROIs matched to actual channel names in dataset (verified from ch_names)
ROIS = {
    "F"  : ["FP1","FP2","AF3","AF4","F7","F8","F1","F2","F3","F4","F5","F6","FZ"],
    "C"  : ["FC1","FC2","FC3","FC4","FC5","FC6","C1","C2","C3","C4","C5","C6","CZ"],
    "T"  : ["T7","T8","TP7","TP8"],
    "PO" : ["P1","P2","P3","P4","P5","P6","P7","P8","PZ",
            "PO3","PO4","PO7","PO8","POZ","O1","O2","OZ"],
}

# Remaining channels not in ROIs (CP region)
# CP1,CP2,CP3,CP4,CP5,CP6,CPZ → part of Central in paper

# Add CP channels to Central ROI (paper Fig.3 shows central includes CP)
ROIS["C"] += ["CP1","CP2","CP3","CP4","CP5","CP6","CPZ"]

def compute_band_power(epoch_data, sfreq):
    """
    epoch_data: (n_channels, n_times) — single epoch
    Returns dict: band -> array(n_channels,) of relative power
    """
    psds, freqs = psd_array_multitaper(
        epoch_data,
        sfreq=sfreq,
        fmin=1.5,
        fmax=45.0,
        bandwidth=2.0,          # TW=2 as in paper
        normalization="full",
        verbose=False,
    )
    total = psds.sum(axis=-1)   # sum across all frequencies
    rel = {}
    for band, (lo, hi) in BANDS.items():
        idx = np.where((freqs >= lo) & (freqs < hi))[0]
        rel[band] = psds[:, idx].sum(axis=-1) / total
    return rel

def roi_average(rel_power, ch_names):
    """Average relative power per ROI."""
    ch_upper = [c.upper() for c in ch_names]
    out = {}
    for roi, electrodes in ROIS.items():
        el_upper = [e.upper() for e in electrodes]
        idx = [i for i, c in enumerate(ch_upper) if c in el_upper]
        if not idx:
            print(f"    ⚠️  ROI {roi}: no matching channels")
            continue
        out[roi] = {b: float(rel_power[b][idx].mean()) for b in BANDS}
    return out

# ── Main loop ────────────────────────────────────────────────────────────────
records = []

subjects = sorted([
    d for d in os.listdir(DERIV_DIR)
    if d.startswith("sub-") and os.path.isdir(os.path.join(DERIV_DIR, d))
])
print(f"Processing {len(subjects)} subjects...\n")

for sub in subjects:
    sub_dir = os.path.join(DERIV_DIR, sub)
    sessions = sorted([
        s for s in os.listdir(sub_dir)
        if s.startswith("ses-") and os.path.isdir(os.path.join(sub_dir, s))
    ])
    for ses in sessions:
        fif_path = os.path.join(
            sub_dir, ses, "eeg",
            f"{sub}_{ses}_task-OE_desc-huber[restEC]_eeg.fif"
        )
        if not os.path.exists(fif_path):
            print(f"  ⚠️  Missing: {sub} {ses}")
            continue

        try:
            epo = mne.read_epochs(fif_path, preload=True, verbose=False)
        except Exception as e:
            print(f"  ❌ Load error {sub} {ses}: {e}")
            continue

        data   = epo.get_data()          # (n_epochs, n_ch, n_times)
        sfreq  = epo.info["sfreq"]
        n_epo  = data.shape[0]
        ch_names = epo.ch_names

        # Compute PSD per epoch, then average relative power across epochs
        band_accum = {b: [] for b in BANDS}
        for ep in range(n_epo):
            rel = compute_band_power(data[ep], sfreq)
            for b in BANDS:
                band_accum[b].append(rel[b])

        mean_rel = {b: np.mean(band_accum[b], axis=0) for b in BANDS}

        # ROI-level averages
        roi_pwr = roi_average(mean_rel, ch_names)

        for roi, bvals in roi_pwr.items():
            rec = {"subject": sub, "session": ses, "roi": roi}
            rec.update(bvals)
            records.append(rec)

        print(f"  ✅ {sub} {ses}: {n_epo} epochs, {len(roi_pwr)} ROIs")

# ── Save ─────────────────────────────────────────────────────────────────────
df = pd.DataFrame(records)
out_path = os.path.join(OUT_DIR, "power_rois.csv")
df.to_csv(out_path, index=False)

print(f"\n{'='*50}")
print(f"✅ Saved: {out_path}")
print(f"   Rows: {len(df)}  (expect ~{len(subjects)*4*4} = subjects×sessions×ROIs)")
print(f"\nPreview:")
print(df.head(8).to_string())
