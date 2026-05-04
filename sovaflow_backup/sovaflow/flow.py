from sovaflow.utils import topomap
from sovachronux.qeeg_psd_chronux import qeeg_psd_chronux
from mne import make_fixed_length_epochs
from mne.channels import make_standard_montage
from mne.io import RawArray
import copy
import numpy as np
from pyprep import PrepPipeline
from mne.preprocessing import ICA
from sklearn.decomposition import FastICA
from sovawica.wica import w_ica_matlab
from sovareject.tools import format_data
from sovaflow.utils import createRaw
from sovareject import eegthresh
from sovareject import rejtrend
from sovareject import rejkurt
from sovareject import spectrumthresh
from sovareject import rejection
from sovareject import metrics as mt
from sovareject._rejection import get_reject_vector
#test
def standardize(raw):
    """Standardize (ALL UPPER) channel positions and names.
    Parameters
    ----------
    raw : instance of Raw
        The raw data to standardize. Operates in-place.
    """
    raw = raw.copy()
    rename = dict()
    for name in raw.ch_names:
        std_name = name.strip('.')
        std_name = std_name.replace(' -REF','')
        std_name = std_name.replace('-REF','')
        std_name = std_name.upper()
        # if std_name.endswith('Z'):
        #     std_name = std_name[:-1] + 'z'
        # if std_name.startswith('FP'):
        #     std_name = 'Fp' + std_name[2:]
        rename[name] = std_name
    raw = raw.rename_channels(rename)
    return raw

def fit_spatial_filter(M,all_channels,keep_channels,mode='demixing'):
    """

    Parameters:
    M : filtro espacial original, demixing si el modo es demixing y viceversa.
    all_channels : canales en el orden del filtro espacial original
    keep_channels : canales en el orden del filtro espacial deseado
    mode : demixing o mixing, dependiendo de cual sea M.

    Returns:

    M : filtro espacial en el orden y modo (mixing,demixing) deseado
    """
    # asumir que all_channels tiene el orden original
    # asumir que keep_channels tiene el orden deseado
    indexes = [all_channels.index(x) for x in keep_channels]

    if mode == 'demixing':
        return M[:,indexes]
    else:
        return M[indexes,:]

def crop_raw_data(raw,events,events_to_keep):
    """
    events: list of tuples (mark,sample)
    raw : Raw MNE Object
    events_to_keep : list of marks to keep
    """
    if events is not None and events_to_keep is not None:

        if type(events_to_keep) != list:
            events_to_keep = [events_to_keep]

        raw_final = []
        fs = raw.info['sfreq']
        for i in range(0,len(events)):
            if events[i][0] in events_to_keep:
                a = events[i][1] #actual
                try:
                    s = events[i+1][1] #siguiente
                    new_raw =raw.get_data()[:,a:s]           
                except:
                    new_raw =raw.get_data()[:,a:]           
                raw_final.append(new_raw)
        raw_all = np.concatenate((raw_final),axis=1)
        raw2 = RawArray(raw_all, raw.info)
        return raw2
    else:
        return raw

def preflow(raw,correct_montage,line_freqs=[],resample=None,montage_kind='standard_1005',ica_method='fastica',fast_mode=False,fun_names_map=standardize,show=False,L_FREQ = 1,H_FREQ = 50,epoch_length=5):
    """
    raw : Raw MNE Object
    correct_montage: list of channels to keep, in the order you want them to be ie ['FP1', 'FPZ', 'FP2', 'AF3', 'AF4', 'F7']. Use standard names in ALL CAPS.
    line_freqs : list of line frequencies to filter , ie [60]
    resample : Frequency to do the resample, if None original sampling frequency will be kept
    montage_kind : Montage Kind as documented in mne.channels.make_standard_montage. Usually 'standard_1005' as it has the greater number of channels.
    ica_method : str, one of 'fastica','infomax', 'picard'
    fast_mode : boolean, for debug purposes. fast_mode = True will skip prep hpica and wicalp
    fun_names_map : function to apply channel renaming, this function should have both as input and output a RAW MNE Object, by default is standardize.
    show : Boolean. True if you want to plot the ica components found.
    events : list of tuples (event_mark [str], event starting sample [int]). Only used if events_to_keep is not None. ie [('rest',0),('p300',1000)]
    events_to_keep : list of str, the marks of the events you want to keep. ie ['rest']
    L_FREQ : high-pass frequency for detrending
    H_FREQ : low-pass frequency
    """

    correct_montage = copy.deepcopy(correct_montage)
    raw = raw.copy() 
    raw,correct_montage= organize_channels(raw,correct_montage,fun_names_map)
    raw,montage = set_montage(raw,montage_kind)

    if correct_montage is not None:
        assert correct_montage == set(raw.info['ch_names'])

    if resample is not None:
        raw = raw.resample(resample, npad='auto', verbose='error') # To not get out of memory on RANSAC
    prep_info ={}
    wica_info ={}

    if not fast_mode:
        prep = run_prep(raw,line_freqs,montage)
        raw = prep.raw.copy()

        prep_info ={'noisy_channels_original':prep.noisy_channels_original,
                'noisy_channels_before_interpolation':prep.noisy_channels_before_interpolation,
                'noisy_channels_after_interpolation':prep.noisy_channels_after_interpolation,
                'bad_before_interpolation':prep.bad_before_interpolation,
                'interpolated_channels':prep.interpolated_channels,
                'still_noisy_channels':prep.still_noisy_channels,
                }
        S,A,W,pca_mean,pre_whitener,_ = run_hpica(raw,L_FREQ,ica_method,show)

        signal,wica_info = run_wicalp(S,A,pca_mean,pre_whitener,raw.info['sfreq'],ica_method,raw.info['ch_names'],h_freq=H_FREQ,epoch_length=epoch_length)
    else:
        class Container(object):
            pass 

        prep = Container()
        prep.raw = raw.copy()
        signal = raw.copy()

    stats = {'prep':prep_info,'wica':wica_info}
    return signal,prep.raw.copy(),stats

def get_power_derivates(signal):
    """
    signal: mne.Epochs object
    """
    # Channel Powers
    data = np.transpose(signal._data,(1,2,0))
    # powers_by_bands --> icpot_d, icpot_t, icpot_a1, icpot_a2, icpot_a, icpot_b, icpot_g
    channel_powers_by_band = run_power_channels(data,signal.info['sfreq'])
    bands_labels = ['delta', 'theta', 'alpha-1', 'alpha-2', 'beta1', 'beta2','beta3', 'gamma']
    output_channels = {'channel_power' : channel_powers_by_band,
              'channels':signal.info['ch_names'],
              'bands':bands_labels}
    return output_channels
def get_ics_power_derivatives(signal,spatial_filter=None):
    """
    signal: mne.Epochs object
    spatial_filter = tuple (A,W, spatial filter ch_names)
    """
    signal = signal.copy()
    bands_labels = ['delta', 'theta', 'alpha-1', 'alpha-2', 'beta1', 'beta2','beta3', 'gamma']

    if spatial_filter is not None:
        # ICs powers
        A,W,spatial_filter_chs = spatial_filter
        intersection_chs = list(set(spatial_filter_chs).intersection(signal.ch_names))
        W_adapted = fit_spatial_filter(W,spatial_filter_chs,intersection_chs,mode='demixing')
        signal.reorder_channels(intersection_chs)
        data_for_ics = np.transpose(signal._data,(1,2,0))

        ic_powers_by_band = run_power_ics(data_for_ics,W_adapted,signal.info['sfreq'])

        if ic_powers_by_band is not None:
            output_ics = {'ics_power' :  ic_powers_by_band,
                'channels':intersection_chs,
                'bands':bands_labels,
                'W':W_adapted}
        else:
            output_ics = None
    else:
        output_ics = None
    return output_ics

def set_montage(raw,montage_kind):
    raw = raw.copy()
    # Montage selection
    # If using standard montage
    montage = make_standard_montage(montage_kind)

    # Convert mne naming system to our system (mne system is not ALLCAPS)
    montage.ch_names = [x.upper() for x in montage.ch_names]
    raw = raw.set_montage(montage, verbose=False)
    return raw,montage


def organize_channels(raw,correct_montage,fun_names_map=standardize):
    raw = raw.copy()
    # Correct the type of ocular channels (Needed because standard montage doesnt have them)
    raw = fun_names_map(raw)
    if correct_montage is not None:
        original_channels = copy.deepcopy(raw.ch_names)
        correct_channels = set(correct_montage).intersection(original_channels)
        drop_channels = set(original_channels) - correct_channels
        raw = raw.reorder_channels(correct_channels)
        # This is actually not necessary, reorder channels drops channels not on the list
        # for ch in drop_channels:
        #     try:
        #         raw = raw.drop_channels([ch])
        #     except:
        #         continue
        return raw,correct_channels
    else:
        return raw,None


def run_prep(raw,line_freqs,montage,show=False):
    raw = raw.copy()
    # Setting up channel prep parameters
    s_rate = raw.info.get("sfreq")
    # maybe use srate to make the harmonics and the phantoms of the base line freq
    all_channels_labels = raw.info.get('ch_names') # [FP1,FPZ,...]
    
    prep_params = {'ref_chs': all_channels_labels,
            'reref_chs': all_channels_labels,
            'line_freqs': line_freqs}
    prep = PrepPipeline(raw, prep_params, montage)
    prep.fit()
    return prep


def run_hpica(raw,l_freq,ica_method,show):
    raw = raw.copy()
    raw = raw.filter(l_freq,None,fir_design='firwin')
    pca_mean = None
    pre_whitener = None
        # ICA
    if ica_method == 'infomax' or ica_method == 'picard':
        ica = ICA(random_state=97, method = ica_method, fit_params=dict(extended=True),verbose=True)
    elif ica_method == 'fastica':
        ica = ICA(random_state=97, method = ica_method,verbose=True)

    if ica_method == 'infomax' or ica_method == 'picard' or ica_method == 'fastica':
        raw.info['bads']=[]
        icafit = ica.fit(raw,verbose=True)
        A = np.dot(icafit.mixing_matrix_.T[:,:icafit.n_components_],icafit.pca_components_[:icafit.n_components_]).T # see ica.py _pick_sources() Notice @ is matrix multiplication and \ is skip line, also (AB).T = B.T A.T for comparison to get_components()
        W = np.dot(icafit.unmixing_matrix_,icafit.pca_components_[:icafit.n_components_]) # see ica.py _transform()
        S = icafit.get_sources(raw)
        pre_whitener = icafit.pre_whitener_
        pca_mean = icafit.pca_mean_
        S = S._data
        if show:
            fig = icafit.plot_components(cmap='seismic',show=show)
        else:
            fig = None
        """
        IS ALL HERE
        _n_pca_comp = self._check_n_pca_components(self.n_pca_components)
        n_ch, _ = data.shape
        # Mixing and unmixing should both be shape (self.n_components_, 2),
        # and we need to put these into the upper left part of larger mixing
        # and unmixing matrices of shape (n_ch, _n_pca_comp)
        pca_components = self.pca_components_[:_n_pca_comp]
        assert pca_components.shape == (_n_pca_comp, n_ch)
        assert self.unmixing_matrix_.shape == \
            self.mixing_matrix_.shape == \
            (self.n_components_,) * 2
        unmixing = np.eye(_n_pca_comp)
        unmixing[:self.n_components_, :self.n_components_] = \
            self.unmixing_matrix_
        unmixing = np.dot(unmixing, pca_components)

        mixing = np.eye(_n_pca_comp)
        mixing[:self.n_components_, :self.n_components_] = \
            self.mixing_matrix_
        mixing = pca_components.T @ mixing
        assert mixing.shape == unmixing.shape[::-1] == (n_ch, _n_pca_comp)

        # keep requested components plus residuals (if any)
        sel_keep = np.concatenate(
        (sel_keep, np.arange(self.n_components_, _n_pca_comp)))
        proj_mat = np.dot(mixing[:, sel_keep], unmixing[sel_keep, :])
        data = np.dot(proj_mat, data)
        """
    if ica_method == 'sklearn':
        transformer = FastICA(n_components=np.linalg.matrix_rank(raw._data),random_state=0)
        S = np.transpose(transformer.fit_transform(np.transpose(raw._data)))
        W = transformer.components_
        A = transformer.mixing_
        white = transformer.whitening_
        if show:
            fig = topomap(A,W,transformer.components_.shape[1],raw.info,cmap='seismic',show=show)
        else:
            fig = None
    return S,A,W,pca_mean,pre_whitener,fig

def run_wicalp(S,A,pca_mean,pre_whitener,s_freq,ica_method,ch_names,h_freq=50,epoch_length=5):
    # Epoch Segmentation
    sources_epoch,_ = format_data(S,s_freq,epoch_length) #segmentacion por epocas paper de Ximena: 2s , pacho 5s

    # wICA
    components = np.array(list(range(S.shape[0])))
    sources_wica,filtered_matrix= w_ica_matlab(sources_epoch,components)
    sources_wica = np.reshape(sources_wica,(S.shape[0],sources_wica.shape[1]*sources_wica.shape[2]),order='F')
    # Reconstruct the mixed signals (eeg channels)

    mixed = np.dot(A,sources_wica)
    
    if ica_method in ['infomax','fastica','picard']: #see ica.py _pick_sources()
        pca_mean = np.reshape(pca_mean,(1,pca_mean.shape[0]),order='F')
        mixed += np.transpose(pca_mean)
        mixed *= pre_whitener
    
    """
        if self.pca_mean_ is not None:
        data += self.pca_mean_[:, None]

    # restore scaling
    if self.noise_cov is None:  # revert standardization
        data *= self.pre_whitener_
    else:
        data = np.dot(linalg.pinv(self.pre_whitener_, cond=1e-14), data)

    return data
    """
    mixedMNE = createRaw(mixed,s_freq,'eeg',ch_names)
    mixedMNE.filter(None,h_freq=h_freq,fir_design='firwin',picks='all')

    return mixedMNE,filtered_matrix

def run_reject(raw,mode='autorej',percentage=10,BAD_CHANNEL_PERCENTAGE=10,MAX_REJECT=10,REJECT_MODES={'kurtosis':'by_channel','amplitude':'by_channel','trend':'by_channel','spectrum':'by_channel'},epoch_length=5):
    raw = raw.copy()
    signal,_ = format_data(raw._data,raw.info['sfreq'],epoch_length) # paper de Ximena: 2s, pacho 5s
    electrodes = (0,signal.shape[0])

    if mode == 'old':
        reject_info ={}
        criteria_labels = ['kurtosis','amplitude','trend','spectrum','total']
        reject_info['criteria'] = criteria_labels
        rej_matrix = [0]*4
        rej_vector = [0]*4

        rej_matrix[2],rej_vector[2] = rejtrend(signal,raw.info['sfreq'],50,0.3,bad_channel_percentage=BAD_CHANNEL_PERCENTAGE)
        kurt, rej_matrix[0], rej_vector[0] = rejkurt(signal,None,5,bad_channel_percentage=BAD_CHANNEL_PERCENTAGE)
        spec,rej_matrix[3],rej_vector[3] = spectrumthresh(signal,-35,35,bad_channel_percentage=BAD_CHANNEL_PERCENTAGE)
        rej_matrix[1],rej_vector[1] = eegthresh(signal,electrodes,-80,80,bad_channel_percentage=BAD_CHANNEL_PERCENTAGE)

        # Conteo final de epocas rechazadas por metodo
        rejtrend_ = signal.shape[2] - np.sum(rej_vector[2])#
        rejkurt_ = signal.shape[2] - np.sum(rej_vector[0])#
        eegthresh_ = signal.shape[2] - np.sum(rej_vector[1]) #
        spectrumthresh_ = signal.shape[2] - np.sum(rej_vector[3])#

        final_vector = np.stack(rej_vector,axis=-1)
        final_vector = np.prod(final_vector,axis=-1)
        signal = rejection(signal,electrodes,final_vector)
    else:
        # Get eeg data
        RECALCULATE = False
        PLOTS = False
        # Signal Parameters

        fs = None

        k = 1.5
        # Statistical Model of the data
        file_mode = False
        duration = None
        MIN_R = 0.3
        STD_STEP = 0.1 # percentage of the std for the steps
        MODE = 'separate' # 'cumulative' or 'separate' # whether to MAX_REJECT is for all criteria or only one
        eegs = [signal]
        poblation = mt.pop_epoch_poblation(eegs,fs,duration,file_mode)
        fs = poblation['fs']
        print('Obtaining Statistics of Metrics')
        metrics,metrics_by_chan = mt.pop_stats_params(poblation,RECALCULATE)

        print('Calculating Thresholds')
        thresholds,thresholds_by_chan = mt.pop_thresholds(metrics,metrics_by_chan,k)

        print('Starting Epoch Rejection')
        final_vector,this_rejection,initial_rejection,final_thresholds,initial_thresholds,criteria_labels = get_reject_vector(signal,fs,thresholds,thresholds_by_chan,metrics,metrics_by_chan,REJECT_MODES=REJECT_MODES,MAX_REJECT = MAX_REJECT,MODE = MODE,STD_STEP = STD_STEP,BAD_CHANNEL_PERCENTAGE = BAD_CHANNEL_PERCENTAGE,MIN_R = MIN_R,output_path=None)
        signal = rejection(signal,electrodes,final_vector)
        reject_info ={}
        reject_info['criteria'] = criteria_labels
        reject_info['metrics'] = metrics
        reject_info['metrics_by_channel'] = metrics_by_chan
        reject_info['initial_thresholds'] = initial_thresholds
        reject_info['final_thresholds'] = final_thresholds
        reject_info['initial_rejection_percentages'] = initial_rejection
        reject_info['final_rejection_percentages'] = this_rejection

    (c, s, t) = signal.shape
    da_eeg_cont = np.reshape(signal,(c,s*t),order='F')
    assert (signal[1,:,1]==da_eeg_cont[1,1*s:2*s]).all() # Verify transposition is done correctly
    signal = createRaw(da_eeg_cont,raw.info['sfreq'],ch_names=raw.info['ch_names'])
    signal = make_fixed_length_epochs(signal,duration=s/signal.info['sfreq'],reject_by_annotation=False,preload=True)    
    return signal,reject_info

def run_power_channels(signal,s_freq):
    cpot_d = np.zeros(signal.shape[0])
    cpot_t = np.zeros(signal.shape[0])
    cpot_a1 = np.zeros(signal.shape[0])
    cpot_a2 = np.zeros(signal.shape[0])
    cpot_b1 = np.zeros(signal.shape[0])
    cpot_b2 = np.zeros(signal.shape[0])
    cpot_b3 = np.zeros(signal.shape[0])
    cpot_g = np.zeros(signal.shape[0])
    #iaf_parameter = np.zeros(signal.shape[0])
    for chan in np.array(list(range(signal.shape[0]))):
        cpot_d[chan], cpot_t[chan], cpot_a1[chan], cpot_a2[chan], cpot_b1[chan], cpot_b2[chan], cpot_b3[chan], cpot_g[chan] = qeeg_psd_chronux(signal[chan,:,:],s_freq)
    return cpot_d, cpot_t, cpot_a1, cpot_a2, cpot_b1, cpot_b2,cpot_b3, cpot_g

def run_power_ics(signal,spatial_filter,s_freq):
    """
    signal: array with shape nchans,points,epochs
    spatial_filter: W demixing matrix, channels in the same order as signal
    """
    if spatial_filter is not None:
        nchans,points,epochs = signal.shape
        signalCont = np.reshape(signal,(nchans,points*epochs),order='F')
        ics = spatial_filter @ signalCont
        ics_epoch = np.reshape(ics,(ics.shape[0],points,epochs),order='F')
        for test_epoch in range(np.max([epochs,10])):
            assert np.all(ics[:,test_epoch*points:(test_epoch+1)*points]==ics_epoch[:,:,test_epoch])
        result = run_power_channels(ics_epoch,s_freq)
        return result
    else:
        return None

