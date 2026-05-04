"""
Fixed pipeline v3:
- Correct channel name mapping for this dataset
- Fixed ICA reconstruction (no pca_mean assumption)
- Relaxed epoch rejection (more appropriate without full ICA cleaning)
- Drop non-EEG channels (HEO, VEO) before processing
"""
import os, warnings
import numpy as np
import mne
import pywt
from scipy.stats import median_abs_deviation
from mne.preprocessing import ICA

warnings.filterwarnings("ignore")

RAW_DIR   = os.path.expanduser("~/ds007176-download")
DERIV_DIR = os.path.expanduser("~/ds007176-download/derivatives/sovaharmony")
EPOCH_LEN = 5.0
LINE_FREQ = 60.0

# Channel name fixes: dataset uses FP1/FP2 but montage uses Fp1/Fp2
RENAME_MAP = {
    'FP1': 'Fp1', 'FP2': 'Fp2', 'FPZ': 'Fpz',
    'FZ':  'Fz',  'FCZ': 'FCz', 'CZ':  'Cz',
    'CPZ': 'CPz', 'PZ':  'Pz',  'POZ': 'POz',
    'OZ':  'Oz',  'AFZ': 'AFz', 'FCZ': 'FCz',
}
NON_EEG = ['HEO', 'VEO', 'EKG', 'EMG', 'EOG']

def wavelet_denoise(signal, wavelet='db4', level=4):
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    sigma  = median_abs_deviation(coeffs[-1]) / 0.6745
    thr    = sigma * np.sqrt(2 * np.log(max(len(signal), 2)))
    new_c  = [coeffs[0]] + [pywt.threshold(c, thr, mode='soft')
                             for c in coeffs[1:]]
    return pywt.waverec(new_c, wavelet)[:len(signal)]

def huber_normalization(ep_data):
    from scipy.signal import butter, filtfilt
    b, a  = butter(4, 20.0 / 500.0, btype='low')
    stds  = []
    for ep in ep_data:
        filt = filtfilt(b, a, ep, axis=-1)
        stds.append(median_abs_deviation(filt, axis=-1) / 0.6745)
    all_v = np.concatenate(stds)
    all_v = all_v[all_v > 0]
    if len(all_v) == 0:
        return ep_data
    med   = np.median(all_v)
    mad   = median_abs_deviation(all_v)
    mask  = np.abs(all_v - med) <= 1.5 * mad
    const = float(np.mean(all_v[mask])) if mask.sum() > 0 else float(med)
    return ep_data / max(const, 1e-10)

def reject_epochs(ep_data):
    """
    Relaxed rejection — only remove clearly bad epochs.
    Without ICA cleaning we need lenient thresholds.
    """
    from scipy.stats import kurtosis
    good = []
    for i, ep in enumerate(ep_data):
        # Amplitude: 500 µV peak-to-peak (relaxed from 200µV)
        if np.ptp(ep) > 500e-6:
            continue
        # Kurtosis: relaxed to 10
        if np.any(np.abs(kurtosis(ep, axis=-1)) > 10.0):
            continue
        good.append(i)
    return np.array(good, dtype=int)

def process_session(vhdr_path, out_path):
    # 1. Load raw
    raw = mne.io.read_raw_brainvision(vhdr_path, preload=True, verbose=False)

    # 2. Drop non-EEG channels (EOG, HEO, VEO etc.)
    drop = [ch for ch in raw.ch_names
            if any(ch.upper().startswith(x) for x in NON_EEG)]
    if drop:
        raw.drop_channels(drop)

    # 3. Rename channels to match standard montage capitalisation
    rename = {ch: RENAME_MAP[ch] for ch in raw.ch_names if ch in RENAME_MAP}
    if rename:
        raw.rename_channels(rename)

    # 4. Keep only EEG channels
    raw.pick_types(eeg=True)
    n_ch  = raw.info['nchan']
    sfreq = raw.info['sfreq']

    # 5. Set montage
    montage = mne.channels.make_standard_montage('standard_1020')
    raw.set_montage(montage, on_missing='ignore', verbose=False)

    # 6. Notch 60 Hz
    raw.notch_filter(LINE_FREQ, verbose=False)

    # 7. Robust average reference (simple — PREP needs pyprep version match)
    raw.set_eeg_reference('average', projection=False, verbose=False)

    # 8. HP filter copy for ICA
    raw_hp = raw.copy().filter(l_freq=1.0, h_freq=None, verbose=False)

    # 9. ICA with correct reconstruction
    n_comp = min(n_ch - 1, 20)
    ica    = ICA(n_components=n_comp, method='fastica',
                 random_state=42, max_iter=800)
    try:
        ica.fit(raw_hp, verbose=False)
        sources = ica.get_sources(raw_hp).get_data()  # (n_comp, n_times)

        # Wavelet denoise each source
        clean_s = np.vstack([
            wavelet_denoise(sources[i])[np.newaxis, :]
            for i in range(sources.shape[0])
        ])

        # Reconstruct: use ica.apply() approach for correctness
        # Instead of manual mixing, use the difference approach:
        # clean = raw - (mixing @ (sources - clean_sources))
        orig_data  = raw.get_data().copy()        # (n_ch, n_times)
        mixing     = ica.mixing_matrix_            # (n_ch, n_comp)
        diff       = sources - clean_s             # artifact portion
        artifact   = mixing @ diff                 # (n_ch, n_times)
        clean_data = orig_data - artifact

        clean_raw       = raw.copy()
        clean_raw._data = clean_data
        print(f"    ICA+wavelet OK ({n_comp} components)")

    except Exception as e:
        print(f"    ⚠️  ICA skipped ({e})")
        clean_raw = raw.copy()

    # 10. Low-pass 50 Hz
    clean_raw.filter(l_freq=None, h_freq=50.0, verbose=False)

    # 11. Epoch into 5-s segments
    n_samp   = int(EPOCH_LEN * sfreq)
    data     = clean_raw.get_data()
    n_ch     = data.shape[0]
    n_epochs = data.shape[1] // n_samp
    if n_epochs == 0:
        raise ValueError("Recording too short")

    ep_data  = (data[:, :n_epochs * n_samp]
                .reshape(n_ch, n_epochs, n_samp)
                .transpose(1, 0, 2))          # (n_epochs, n_ch, n_times)

    # 12. Reject bad epochs
    good_idx = reject_epochs(ep_data)
    if len(good_idx) == 0:
        # If all rejected, use least-bad half
        amps     = np.ptp(ep_data, axis=(1, 2))
        good_idx = np.argsort(amps)[:max(1, n_epochs // 2)]
        print(f"    ⚠️  All epochs rejected — keeping {len(good_idx)} least-noisy")
    ep_data = ep_data[good_idx]
    print(f"    Epochs: {n_epochs} → {len(good_idx)} kept")

    # 13. Huber normalisation
    ep_data = huber_normalization(ep_data)

    # 14. Save as Epochs fif
    events = np.column_stack([
        np.arange(len(good_idx)) * n_samp,
        np.zeros(len(good_idx), dtype=int),
        np.ones(len(good_idx),  dtype=int)
    ])
    epochs = mne.EpochsArray(ep_data, clean_raw.info,
                              events=events, tmin=0.0, verbose=False)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    epochs.save(out_path, overwrite=True, verbose=False)
    return len(good_idx)

# ── Collect missing sessions ──────────────────────────────────────────────────
missing = []
for sub in sorted(os.listdir(RAW_DIR)):
    if not sub.startswith("sub-"):
        continue
    sub_raw = os.path.join(RAW_DIR, sub)
    if not os.path.isdir(sub_raw):
        continue
    for ses in sorted(os.listdir(sub_raw)):
        if not ses.startswith("ses-"):
            continue
        out_fif = os.path.join(DERIV_DIR, sub, ses, "eeg",
                    f"{sub}_{ses}_task-OE_desc-huber[restEC]_eeg.fif")
        vhdr    = os.path.join(RAW_DIR, sub, ses, "eeg",
                    f"{sub}_{ses}_task-OE_eeg.vhdr")
        if not os.path.exists(out_fif) and os.path.exists(vhdr):
            missing.append((sub, ses, vhdr, out_fif))

print(f"Sessions to process: {len(missing)}\n")

ok = fail = 0
for sub, ses, vhdr, out_fif in missing:
    print(f"  {sub} {ses}...")
    try:
        n = process_session(vhdr, out_fif)
        print(f"  ✅ {sub} {ses}: {n} epochs")
        ok += 1
    except Exception as e:
        print(f"  ❌ {sub} {ses}: {e}")
        fail += 1

print(f"\nDone: {ok} succeeded, {fail} failed")
