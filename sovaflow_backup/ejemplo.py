import mne

filename = "Y:\drives\Raw\Reinsertado\CI_R20_REST.cnt"


raw = mne.io.read_raw_cnt(filename,preload=True)
print('ok')