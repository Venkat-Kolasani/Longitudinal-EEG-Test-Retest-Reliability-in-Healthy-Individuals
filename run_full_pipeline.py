import sys, os
sys.path.insert(0, os.path.expanduser(
    "~/eeg_replication/eeg_harmonization"))

# Patch astropy import issue before importing sovaharmony
try:
    from astropy.stats import mad_std
except Exception:
    # astropy not available — patch it with scipy equivalent
    import numpy as np
    from scipy.stats import median_abs_deviation
    import types, astropy.stats as _as
    _as.mad_std = lambda x, **kw: median_abs_deviation(
        x, scale='normal', **{k:v for k,v in kw.items()
        if k != 'ignore_nan'})

from sovaharmony.preprocessing import harmonize

DATASET = {
    'name'         : 'ds007176',
    'input_path'   : os.path.expanduser('~/ds007176-download'),
    'layout'       : {
        'extension'   : '.vhdr',
        'task'        : 'OE',
        'suffix'      : 'eeg',
        'return_type' : 'filename'
    },
    'args'          : {'line_freqs': [60]},
    'group_regex'   : '(.+).{3}',
    'events_to_keep': None,
    'run-label'     : 'restEC'
}

print("Starting full pipeline run...")
print("This will take 3-5 hours. Do not close terminal.")
print("="*50)

harmonize(DATASET)
