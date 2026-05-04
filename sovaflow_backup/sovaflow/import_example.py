import mne
import scipy.io as sio
import numpy as np

mat = sio.loadmat(r"C:\Users\user\Desktop\507_Depression_REST.mat")
eeg2 = mat['EEG']
#build a list of keys and values for each entry in the structure
def squeeze_list(val,limit =10000):
    val = similar_to_list(val)

    if type(val) != list:
        return val
    
    l = len(val)

    if l == 0:
        return None

    while l == 1:
        val = squeeze_list(val[0])

        if type(val) != list:
            return val
    l = len(val)

    if limit is None:
        not_too_large = True
    else:
        not_too_large = l < limit
    if l > 1 and not_too_large and type(val)==list:
        return [squeeze_list(x) for x in val]
    else:
        return val

def as_list(x):
    if type(x) is list:
        return x
    elif type(x) is np.ndarray:
        return x.tolist()
    elif type(x) is tuple:
        return list(x)
    else:
        return [x]

def similar_to_list(x):
    x2 = as_list(x)
    if len(x2) == 1:
        return x2[0]
    else:
        return x2

def struct_to_dict(struct):
    vals = struct[0,0] #<-- set the array you want to access. 
    keys = struct[0,0].dtype.descr
    out = {}
    for i in range(len(keys)):
        key = keys[i]
        field = key[0]
        if field == 'event':
            print('here')
        val = vals[field]  # squeeze is used to covert matlat (1,n) arrays into numpy (1,) arrays. 
        val = val.tolist()
        out[field] = squeeze_list(val)
        #if type(out[field][0]) == list:

        #    val = [struct_to_dict(x) for x in out[field]]
        #    out[field] = squeeze_list(val)


    return out

eeg = struct_to_dict(eeg2)
print('done')