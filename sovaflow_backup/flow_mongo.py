"""
Resting EEG Processing Pipeline
"""
#%% Module Imports

# Basic Modules

import logging
import matplotlib.pyplot as plt
import numpy as np
import copy
from csv import writer as csv_writer
from datetime import datetime
from math import ceil
from os.path import join as os_join
from os.path import split as os_split
from os.path import splitext as os_splitext
from os.path import isfile as os_isfile
from traceback import format_exc

# External Modules
from mne.channels import make_standard_montage
from mne.io import read_raw_cnt
from mne.io import read_raw_eeglab
from mne.io import read_raw_fif
from mne.io import read_raw_brainvision
from mne.io import read_epochs_eeglab
from mne.io import read_raw_bdf
from mne.viz.montage import plot_montage
from mne.preprocessing import ICA
from mne.preprocessing import infomax_
from mne import create_info
from mne import EpochsArray
from multiprocessing import Process
from pymongo import MongoClient
from pytictoc import TicToc
from sklearn.decomposition import FastICA
from scipy.io import savemat as sio_savemat

# Local 3rd Party Modules
from pyprep.prep_pipeline import PrepPipeline

# Our Modules
from sovachronux.qeeg_psd_chronux import qeeg_psd_chronux
from sovaflow.utils import as_list
from sovaflow.utils import topomap
from sovaflow.utils import scrollPlot
from sovaflow.utils import createRaw
from sovaflow.utils import save_json
from sovaflow.utils import cfg_logger
from sovareject.tools import format_data
from sovareject import eegthresh
from sovareject import rejtrend
from sovareject import rejkurt
from sovareject import spectrumthresh
from sovareject import rejection
from sovawica.wica import w_ica_matlab


def config_params(path,filename,montage_kind='standard_1020',drop_channels=[],line_freqs=[],spatial_filter=None,resample=0,overwrite=False):
    """Sets the default config dictionary for a single EEG register.
    Parameters
    ----------
    path : string
        Directory of the raw (unprocessed) EEG file.
    filename : string
        Filename including extension of the raw (unprocessed) EEG file.
        Extension should be either .cnt or .set .
    montage_kind : string, default='standard_1020'
        Name of a montage_kind supported by mne.
        See mne.channels.make_standard_montage documentation.
    drop_channels : list of strings, default=[]
        List of the names of the channels to drop before the pipeline.
        In example the names of the non-eeg channels.
    line_freqs : list of floats, default=[]
        List of line frequencies to attenuate.
        In example the fundamental of the line frequency and its harmonics.
    spatial_filter : array-like of shape (n_components, n_channels), default=None
        Spatial filter demixing matrix to obtain the components to analyze.
    resample : float, default=0
        The frequency use to resample the data.
        If 0 no resample is done.
    overwrite : bool, default=False
        Indicates whether to reanalyze and overwrite a register already done.
        Whether is done or not is determined by the existence output files in
        the derivatives directory.
    Returns
    -------
    cfg : dictionary
        The default configuration dictionary for the pipeline.
    Examples
    --------
    >>> cfg = config_params(path,filename,montage_kind,drop_channels,line_freqs,spatial_filter,resample,overwrite)
    """
    #route = os_split(path)
    (name, extension) = os_splitext(filename)
    components = filename.split("_")
    path_derivatives = path.replace("RawData", "Derivatives")

    cfg = \
    {
        # Recording Data
        'file_name' :name ,
        'ext' : extension,
        'label':components[0],
        'session':components[1][4:],
        'task':components[2][5:],
        'drop_channels':drop_channels,
        'montage_kind':montage_kind,

        # Tag Params
        'resTag':'RS',
        'rawTag':'RAW',
        'timeTag':'0time',
        'specTag':'1freq',

        # Plot Params
        'remove_dc':False,
        'show':False,
        'block':False,
        'save_img':False,
            
        # Processing Params
        'resample':resample,
        'line_freqs':line_freqs,
        'prep_version':'PYPREP',
        'ica_version':'sklearn',
        'spatial_filter':spatial_filter,
        
        # Paths
        'img_path':path_derivatives,
        'raw_path':path,
        'prep_path':path_derivatives,
        'HPica_path':path_derivatives,
        'wicaLP_path':path_derivatives,
        'reject_path':path_derivatives,
        'power_path':path_derivatives,
        'ics_path':path_derivatives,
        'log_path':path_derivatives,

        # Saving Params
        'overwrite':overwrite,
        'save_PREP':False,
        'save_HPica':False,
        'save_wicaLP':False,
        'save_reject':False,
        'save_power':True
    }
    return cfg

def many_flows(paths_,filenames,project,montage_kind='standard_1020',drop_channels=[],line_freqs=[],spatial_filter=None,resample=0,overwrite=False,pipe_msg=None,pipe_bar=None):
    """Processes many EEG files through the pipeline (single_flow).     
    Parameters
    ----------
    paths : list of strings
        List of directories of the raw (unprocessed) EEG files.
    filenames : list of strings
        List of filenames including extension of the raw (unprocessed) EEG files.
        Extension should be either .cnt or .set .
    project : string
        Name of the mongo database in the "mongodb://localhost:27017/" mongo server.
        The database should have the subjects and records collections.
    montage_kind : string, default='standard_1020'
        Name of a montage_kind supported by mne of the EEG files.
        Assumed the same for all EEG files.
        See mne.channels.make_standard_montage documentation.
    drop_channels : list of strings, default=[]
        List of the names of the channels to drop before the pipeline.
        In example the names of the non-eeg channels.
        Assumed the same for all EEG files.
    line_freqs : list of floats, default=[]
        List of line frequencies to attenuate.
        In example the fundamental of the line frequency and its harmonics.
        Assumed the same for all EEG files.
    spatial_filter : array-like of shape (n_components , n_channels), default=None
        Spatial filter demixing matrix to obtain the components to analyze.
        Assumed the same for all EEG files.
    resample : float, default=0
        The frequency use to resample the data.
        If 0 no resample is done.
        Assumed the same for all EEG files.
    overwrite : bool, default=False
        Indicates whether to reanalyze and overwrite a register already done.
        Whether is done or not is determined by the existence output files in
        the derivatives directory.
        Assumed the same for all EEG files.
    pipe_msg : multiprocessing.Pipe instance, default=None
        Pipe in which the status of single_flow will be send.
        Assumed the same for all EEG files.
        In general these are string type messages.
    pipe_bar : multiprocessing.Pipe instance, default=None
        Pipe in which the status of many_flows will be send.
        Assumed the same for all EEG files.
        The percentage of completation in respect to all files is sent.
        In general these are float messages intended for a progress bar.
    Returns
    -------
    None
    Examples
    --------
    >>>_,spatial_filter = get_spatial_filter()
    >>>montage_kind = 'standard_1020'
    >>>drop_channels = ['CB2','CB1','65','66','M1','M2']
    >>>line_freqs = []
    >>>resample = 256
    >>>many_flows(paths,filenames,project,montage_kind,drop_channels,\
    >>>line_freqs,spatial_filter,resample,overwrite,pipe,pipe2)
    """
    client = MongoClient("mongodb://localhost:27017/")
    project = client[project]
    if filenames == None:
        #print(paths_)
        filenames = [os_split(path)[1] for path in paths_]
        paths = [os_split(path)[0] for path in paths_]
    else: 
        paths = paths_
    assert len(filenames)==len(paths)
    if pipe_bar is not None:
        p_output, p_input = pipe_bar
    else:
        p_output, p_input = None,None
    send(0,p_input)
    for i in range(len(paths)):
        # Assume constant experiment characteristics (montage,drop,line,spatial filter)
        cfg = config_params(paths[i],filenames[i],montage_kind,drop_channels,line_freqs,spatial_filter,resample,overwrite)
        log, date = cfg_logger(cfg['log_path'])
        single_flow(cfg, log, date, project,pipe_msg)
        send(ceil((i+1)*100/len(paths)),p_input)
        #print('file:',i+1)
    send(100,p_input)

def update_task_result(daset,sub_id,session,task,dict,result_field,mode='set'):
    """Deprecated Function. Used to update a record in a subject in the old
    embedded database document model.
    Parameters
    ----------
    daset : instace of pymongo.database.Database
        The database to update.
    sub_id : string
        id of the subject to update.
    session : string
        session of the record that will be updated.
    task : string
        task of the record that will be updated.
    dict : dictionary
        document-like dictionary to save in mongo.
    result_field : string
        the field in which to save the dictionary.
    mode : string, 'set'|'push', default='set'
        Indicates whether to set or push the dictionary into de mongo document.
    Returns
    -------
    None
    Examples
    --------
    >>>update_task_result(daset,subs[index]['_id'],sessions[index],tasks[index],current_dict,'prep')
    """
    filter = {'_id':sub_id}
    if mode == 'set':
        update = {'$set':{'sessions.$[s].tasks.$[t].'+result_field:dict}}
    elif mode == 'push':
        update = {'$push':{'sessions.$[s].tasks.$[t].'+result_field:dict}}
        # this was to push result into an array...
    array_filters = [{'s.label': session},{'t.label':task}] 
    daset.subjects.update_one(filter,update,array_filters=array_filters,upsert=True)

def update_record_derivative(daset,label,session,task,result_field,dict,logger=None,p_input=None):
    """Updates a record in the records collection.
    Parameters
    ----------
    daset : instace of pymongo.database.Database
        The database to update.
        If None the update is skipped.
    sub_id : string
        id of the subject to update.
    session : string
        session of the record that will be updated.
    task : string
        task of the record that will be updated.
    dict : dictionary, default=[]
        document-like dictionary to save in mongo.
    result_field : string
        the field in which to save the dictionary.
    logger : instance of logging.logger, default=None
        the logger into which log exceptions.
        If None it is ignored. No log is done.
    p_input : multiprocessing.connection.Connection, default=None
        one of the ends of a multiprocessing.Pipe instance
        in which the fail messages will be send.
    Returns
    -------
    Number of matched documents. Should be 1 for correct behaviour.
    Examples
    --------
    >>>update_record_derivative(daset,label,session,task,'prep',current_dict,logger,p_input)
    """
    if daset is not None:
        filter = {'subject':label,'session':session,'task':task}
        update = {'$set':{result_field:dict}}
        result = daset.records.update_one(filter,update)
        if logger is not None and p_input is not None:
            if result.matched_count != 1:
                dummy_str = 'Error writing ' + result_field + ' to the database. {} documents were changed'.format(result.matched_count)
                print(dummy_str,flush=True)
                send(dummy_str,p_input)
                logger.info(dummy_str)
                raise Exception('DatabaseError')
        return result.matched_count
    else:
        print('No mongo database given... skipping database update.')
        return None

def get_record_field(daset,subject,session,task,result_field):
    """Gets a result (derivative) field of a particular record
    given the subject,session and task.
    Parameters
    ----------
    daset : instace of pymongo.database.Database
        The database to update.
    subject : string
        id of the subject to update.
    session : string
        session of the record that will be updated.
    task : string
        task of the record that will be updated.
    result_field : string
        the field that will be extracted.
    Returns
    -------
    None
    Examples
    --------
    >>>update_record_derivative(daset,label,session,task,'prep',current_dict,logger,p_input)
    """

    filter = {'subject':subject,'session':session,'task':task}
    result = daset.records.find_one(filter,{'_id':0,result_field:1})
    return result.get(result_field,None)

def send(msg,p_input):
    """Sends a message through a pipe.
    Parameters
    ----------
    msg : string
        The message to send.
    p_input : multiprocessing.connection.Connection
        One of the ends of a multiprocessing.Pipe instance
        in which the fail messages will be send
    Returns
    -------
    None
    Examples
    --------
    >>>send('Hello',p_input)
    """
    if p_input is not None:
        p_input.send(msg)
    #print('Sending')

def mne_open(filename):
    """
    Function wrapper to read many eeg file types.
    Returns the Raw mne object or the RawEpoch object depending on the case. 
    """

    if '.set' in filename:
        try:
            return read_raw_eeglab(filename,preload=True)
        except:
            return read_epochs_eeglab(filename)
    elif '.cnt' in filename:
        return read_raw_cnt(filename,preload=True)
    elif '.vhdr' in filename:
        return read_raw_brainvision(filename,preload=True)
    elif '.bdf':
        return read_raw_bdf(filename,preload=True)
    else:
        return None

def standardize(raw):
    """Standardize (ALL UPPER) channel positions and names.
    Parameters
    ----------
    raw : instance of Raw
        The raw data to standardize. Operates in-place.
    """
    rename = dict()
    for name in raw.ch_names:
        std_name = name.strip('.')
        std_name = std_name.upper()
        # if std_name.endswith('Z'):
        #     std_name = std_name[:-1] + 'z'
        # if std_name.startswith('FP'):
        #     std_name = 'Fp' + std_name[2:]
        rename[name] = std_name
    raw.rename_channels(rename)



def single_flow(cfg,logger,currentDT,daset=None,pipe=None):
    """Processes a file with a 'cfg' configuration dictionary.
    Logs the procedure through a logger given a currentDT date.
    The results are saved in a mongo database givent by 'daset'.
    Some minimal procedure messages may be send through an a pipe
    to inform another process.
    The Processing Pipeline is as follows:
    PREP
    Highpass 1Hz (Detrend)
    ICA + Wavelet Denoising
    Lowpass 50Hz 
    Epoch Rejection
    EEG Power Calculation
    Spatial Filtering
    IC Power Calculation
    Parameters
    ----------
    logger : instance of logging.logger
        the logger into which log exceptions.
    currentDT : instance of datetime.datetime
        The current date and time.
    daset : instace of pymongo.database.Database, default=None
        The mongo database to use for eegs.
        If None, database functionality will be skipped.
    pipe : multiprocessing.Pipe instance, default=None
        Pipe in which the status of single_flow will be send.
        In general these are string type messages.
    cfg : dictionary
        Instance of a configuration dictionary 
        with the following keys:

        ### Recording Data ###

        file_name : string
            Name of the eeg file without extension.
        ext : string
            Extension of the file.
        label : string
            Subject label according to the database.
        session : string
            Session associated to the eeg file according
            to the database.
        task : string
            Task associated to the eeg file according
            to the database.
        drop_channels : list of strings
            List of channels to drop at the start of the
            pipeline. All Upper Case.
            If correct_montage is not None, it will be
            overwritten with eeg_channels - correct_montage.
        correct_montage : list of strings
            List of channels to retain and in order.
            All Upper Case.
            The Spatial Filter should have the same order.
            If None, drop_channels will be used.
        montage_kind : string
            MNE montage to be used for sensor locations.

        ### Tag Params ###
        Each step saves an image with 
        the eeg in time and frequency.
        These images have a tag for each
        characteristic of the signal for 
        ease of identification.

        resTag : string
            Tag for resample frequency.
        rawTag : string
            Tag for raw signal.
        timeTag : string
            Tag for temporal plot.
        specTag : string
            Tag for frequency plot.

        ### Plot Params ###

        remove_dc : bool
            Whether to remove the dc component
        from the plots.
            show : bool
            Whether to show the figure in execution
            or just generate it.
        block : bool
            If show is true this controls whether to
            stop execution until the figure is closed
            or continue with figures open.
            If show is false this isnt used.
        save_img : bool
            Whether to save the images of the signal
            as it passed through the pipeline or not.

        ### Processing Params ###

        resample : float
            Frequency used for resampling.
            If 0 no resampling is done.
        line_freqs : list of floats
            Line frequencies to attenuate in PREP.
        ica_version : string
            Ica algorithm to use. One of these:
            'sklearn','infomax','picard','fastica','alvarouc'
        spatial_filter : numpy.ndarray
            Demixing Matrix to get components from the eeg continous signal.

        ### Paths ###
        These are the paths in which results will be saved
        or from where the files will be read.
        They should be absolute.

        img_path : string
            path in which to save images.
        raw_path : string
            path where the raw eeg file to process is located.
        prep_path : string
            path in which to save the eeg preprocessed file.
        HPica_path : string
            path in which to save the independent components
            obtained for wavelet denoising
        wicaLP_path : string
            path in which to save the signal after the wavelet ICA
            denoising.
        reject_path : string
            path in which to save the results of the epoch rejection.
        power_path : string
            path in which to save the relative power of the eeg signal
            after processing
        ics_path : string
            path in which to save the independent components gotten
            through spatial filtering.
        log_path : string
            path in which to save the logs.

        ### Saving Params ###
        Configuration for file-saving in each step.
        Note that all (except the signals) are saved
        in the database always. This saving refers to
        files in the filesystem.

        overwrite : bool
            Whether to overwrite or not an already
            processed file given the 'preprocessed'
            flag in the database document of the eeg 
            record
        save_PREP : bool
            Whether to save the PREP results, the PREP
            processed EEG file is always saved because
            of a known bug.
        save_HPica : bool
            Whether to save the signal after
            the Detrending and the ICA.
        save_wicaLP : bool
            Whether to save the signal after
            the wavelet denoising
        save_reject : bool
            Whether to save the signal and the rejection results.
        save_power : bool
            Whether to save the power results for eeg and ICs.

    """
    if isinstance(daset, str):
        #print(daset)
        client = MongoClient("mongodb://localhost:27017/")
        daset = client[daset]
        #print(client)
        #print(daset)

    if pipe is not None:
        p_output, p_input = pipe
    else:
        p_input = None
        p_output = None
    
    file_name = cfg['file_name']
    ext = cfg['ext']
    resTag = cfg['resTag']
    resample = cfg['resample']
    overwrite=cfg['overwrite']
    prep_version = 'PYPREP' # PREPY (my version) is deprecated.
    ica_version=cfg['ica_version']
    power_path = cfg['power_path']
    raw_path = cfg['raw_path']
    correct_montage = cfg.get('correct_montage', None)
    drop_channels = cfg.get('drop_channels', None)
    montage_kind = cfg['montage_kind']
    rawTag = cfg['rawTag']
    remove_dc =cfg['remove_dc']
    show = cfg['show']
    block = cfg['block']
    timeTag = cfg['timeTag']
    specTag = cfg['specTag']
    img_path = cfg['img_path']
    prep_path = cfg['prep_path']
    log_path = cfg['log_path'],
    line_freqs = cfg['line_freqs']
    save_PREP = cfg['save_PREP']
    label = cfg['label']
    session = cfg['session']
    task = cfg['task']
    save_HPica = cfg['save_HPica']
    HPica_path = cfg['HPica_path']
    save_wicaLP = cfg['save_wicaLP']
    wicaLP_path = cfg['wicaLP_path']
    save_power = cfg['save_power']
    save_reject = cfg['save_reject']
    reject_path = cfg['reject_path']
    ics_path = cfg['ics_path']
    spatial_filter = cfg.get('spatial_filter', None)
    save_img = cfg.get('save_img',None)

    #outlet.push_sample(['1'])
    #sys.stdout.write('heck')
    
    # Indexing
    dummy_str = 'Processing ' + file_name
    print(dummy_str, flush=True)
    send(dummy_str,p_input)

    # To skip:
    #update_record_derivative(daset,label,session,task,'preprocessed',True,logger,p_input)
    #return 0

    # Timing 
    clk = TicToc()
    clk.tic()
    clk_by_stage = TicToc()

    # Check if file was already power-preprocessed under same parameters
    #title = file_name + '_'+resTag+str(int(resample)) + '_' + prep_version +'_' +'HP'+'_' +ica_version  +'_' + 'wica' + '_' + 'mixed' +'_'+'LP' + '_' + 'reject' + '_power.csv'
    checkName = False # just check the db
    #checkName = os_join(power_path, title)

    if daset is not None:
        preprocessed = get_record_field(daset,label,session,task,'preprocessed')
    else:
        FLAG = {}
        # PREP FLAG
        title = file_name + '_' +resTag+str(int(resample)) + '_' + prep_version
        checkName = os_join(prep_path ,  title + '_raw.fif')
        FLAG['PREP'] = os_isfile(checkName)

        # HPICA
        title = file_name + '_'+resTag+str(int(resample)) + '_' + prep_version +'_' +'HP'+'_' +ica_version
        checkName = os_join(HPica_path , title +'.mat')
        FLAG['HPICA'] = os_isfile(checkName)

        # WICALP
        title = file_name + '_'+resTag+str(int(resample)) + '_' + prep_version +'_' +'HP'+'_' +ica_version  +'_' + 'wica' + '_' + 'mixed' +'_'+'LP'
        checkName = os_join(wicaLP_path , title+ '_raw.fif')
        FLAG['WICALP'] = os_isfile(checkName)

        
        # Check if file was already power-preprocessed under same parameters
        title = file_name + '_'+resTag+str(int(resample)) + '_' + prep_version +'_' +'HP'+'_' +ica_version  +'_' + 'wica' + '_' + 'mixed' +'_'+'LP' + '_' + 'reject' + '_power.csv'
        checkName = os_join(power_path, title)
        if os_isfile(checkName) and not overwrite:
            preprocessed = True
        else:
            preprocessed = False

    if bool(preprocessed) and not overwrite:
        dummy_str = file_name+ext +' already preprocessed.'
        print(dummy_str,flush=True)
        send(dummy_str,p_input)
        logger.info(dummy_str)
        return False

    # if os_isfile(checkName) and not overwrite:
    #     dummy_str = 'Power file for ' +file_name+ext +' already existed.'
    #     print(dummy_str,flush=True)
    #     send(dummy_str,p_input)
    #     logger.info(dummy_str)
    #     return False

    # Read Raw File
    dummy_str = 'Reading File'
    send(dummy_str,p_input)
    raw_fullpath = os_join(raw_path,file_name)
    try:
        raw = mne_open(raw_fullpath+ext)
    except:
    # if ext == '.cnt':
    #     raw = read_raw_cnt(raw_fullpath+'.cnt', preload=True)
    # elif ext == '.set':
    #     raw = read_raw_eeglab(raw_fullpath +'.set', preload=True)
    # else:
        dummy_str = 'Couldnt find file or unsupported type: ' + file_name + ext 
        print(dummy_str,flush=True)
        send(dummy_str,p_input)
        logger.info(dummy_str)
        return False



    # Correct the type of ocular channels (Needed because standard montage doesnt have them)
    dummy_str = 'Dropping non-eeg channels'
    send(dummy_str,p_input)
    try:
        # mappings = [{'HEO': 'eog'},{'VEO': 'eog'},{'EMG': 'emg'},{'EKG': 'ecg'}]
        # for item in mappings:
        #     try:
        #         raw.set_channel_types(mapping=item)
        #     except:
        #         #dummy_str = 'Couldnt map ' + str(map) + ' for ' +file_name+ext
        #         #print(dummy_str,flush=True)
        #         #send(dummy_str,p_input) # Not really necessary
        #         logger.info(dummy_str)
        #         trace = format_exc()
        #         logger.info(trace)
        #         continue
        
        standardize(raw)
        if correct_montage is not None:
            original_channels = copy.deepcopy(raw.ch_names)
            correct_channels = set(correct_montage).intersection(original_channels)
            drop_channels = set(original_channels) - correct_channels
            raw.reorder_channels(correct_montage)


        for ch in drop_channels:
            try:
                raw.drop_channels([ch])
            except:
                dummy_str = 'Couldnt drop ' + str(ch) + ' for ' +file_name+ext
                #print(dummy_str,flush=True)
                #send(dummy_str,p_input) # Not really necessary
                logger.info(dummy_str)
                #trace = format_exc()
                #logger.info(trace)
                continue
        

        # Getting rid of ocular channels for EEG preprocessing
        # raw.pick_types(meg=False,eeg=True,eog=False,emg=False,ecg=False)

        # Montage selection
        # If using standard montage
        montage = make_standard_montage(montage_kind)

        # Convert mne naming system to our system (mne system is not ALLCAPS)
        montage.ch_names = [x.upper() for x in montage.ch_names]
        raw.set_montage(montage, verbose=False)

        # Save raw images

        title = file_name + '_' + rawTag

        if save_img:
            fig = raw.plot(title=title,remove_dc=remove_dc,show=show,block=block,scalings='auto')
            fig.savefig(os_join(img_path, title + '_'+timeTag+'.png'))

            fig = raw.plot_psd(average=True,show=show)
            fig.savefig(os_join(img_path,  title+ '_'+specTag +'.png'))
            if show:  plt.close('all')

        # Resample to not get out of memory in RANSAC
        if resample != 0:
            raw.resample(resample, npad='auto', verbose='error') # To not get out of memory on RANSAC

        title = file_name + '_'+resTag+str(int(resample))

        if save_img:
            fig = raw.plot(title=title,remove_dc=remove_dc,show=show,block=block,scalings='auto')
            fig.savefig(os_join(img_path, title + '_'+timeTag +'.png'))

            fig = raw.plot_psd(average=True,show=show)
            fig.savefig(os_join(img_path, title + '_'+specTag +'.png'))

            if show:  plt.close('all')

        ## To skip:
        #update_record_derivative(daset,label,session,task,'preprocessed',True,logger,p_input)
        #return 0

        # PREP
        dummy_str = 'Running PREP Pipeline, this may take a while...'
        send(dummy_str,p_input)
        clk_by_stage.tic()
        # Setting up channel prep parameters
        s_rate = raw.info.get("sfreq")
        all_channels_labels = raw.info.get('ch_names') # [FP1,FPZ,...]
        all_channels = np.arange(0,len(all_channels_labels)) # [0,1,...], to be able to take picks of vectors
        referenceChannels = all_channels
        evaluationChannels = all_channels

    except Exception:
        dummy_str = 'Couldnt import ' +file_name+ext
        print(dummy_str,flush=True)
        send(dummy_str,p_input)
        logger.info(dummy_str)
        trace = format_exc()
        logger.info(trace)
        return False

    # Check if prep file was already done
    title = file_name + '_' +resTag+str(int(resample)) + '_' + prep_version
    checkName = os_join(prep_path ,  title + '_raw.fif')
    #dummy_str = checkName
    #print(dummy_str,flush=True)
    #send(dummy_str,p_input)
    if not(os_isfile(checkName)) or overwrite:
        try:
            if prep_version == 'PYPREP':
                prep_params = {'ref_chs': all_channels_labels,
                        'reref_chs': all_channels_labels,
                        'line_freqs': line_freqs}
                multitaper_filter = line_freqs
                prep = PrepPipeline(raw, prep_params, montage)
                prep.fit()
                signal = prep.raw
                interpolatedChannelsNumbers = list(map(lambda x: raw.info['ch_names'].index(x), prep.interpolated_channels))
                stillNoisyChannelsNumbers = list(map(lambda x: raw.info['ch_names'].index(x), prep.still_noisy_channels))
                interpolatedChannels = prep.interpolated_channels
                stillNoisyChannels = prep.still_noisy_channels
                referenceSignal = prep.reference_after_interpolation
                try:
                    noisy_stats_original = prep.noisy_channels_original
                    noisy_stats_before_interpolation = prep.noisy_channels_before_interpolation
                    noisy_stats_after_interpolation = prep.noisy_channels_after_interpolation
                except:
                    noisy_stats_original = 'NA'
                    noisy_stats_before_interpolation = 'NA'
                    noisy_stats_after_interpolation = 'NA'
        except Exception:
            dummy_str = "An exception occurred in PREP for " + file_name 
            print(dummy_str,flush=True)
            send(dummy_str,p_input)
            trace = format_exc()
            logger.info(dummy_str)
            logger.info(trace)
            return False
    
        # Save PREP images and output
        time_prep = clk_by_stage.tocvalue()
        title = file_name + '_'+resTag+str(int(resample)) + '_' + prep_version

        if save_img:
            fig = signal.plot(title=title,remove_dc=remove_dc,show=show,block=block,scalings='auto')
            fig.savefig(os_join(img_path, title + '_'+timeTag +'.png'))

            fig = signal.plot_psd(average=True,show=show)
            fig.savefig(os_join(img_path, title + '_'+specTag +'.png'))

            if show:  plt.close('all')

        title = file_name + '_' +resTag+str(int(resample)) + '_' + prep_version
        prep_name = title
        prep_dir = os_join(prep_path, title)
        if True: #save_PREP: #For now we will always need to save this, else it wont work
            signal.save(prep_dir + '_raw.fif',overwrite=True)

        stillNoisyChannelsNumbers = as_list(stillNoisyChannelsNumbers) if stillNoisyChannelsNumbers is not None else []
        interpolatedChannelsNumbers = as_list(interpolatedChannelsNumbers) if interpolatedChannelsNumbers is not None else []
        stillNoisyChannels = as_list(stillNoisyChannels) if stillNoisyChannels is not None else []
        interpolatedChannels = as_list(interpolatedChannels) if interpolatedChannels is not None else []
        dummy_str = 'interpolated channels: ' + ' '.join(interpolatedChannels)
        send(dummy_str,p_input)
        dummy_str = 'still noisy channels: ' + ' '.join(stillNoisyChannels)
        send(dummy_str,p_input)
        try:
            interpolatedChannelsNumbers.sort()
            stillNoisyChannelsNumbers.sort()
        except Exception:
            dummy_str = 'Couldnt sort interpolated and still noisy channels for ' +file_name+ext
            print(dummy_str,flush=True)
            send(dummy_str,p_input)
            logger.info(dummy_str)
            trace = format_exc()
            logger.info(trace)
        
        outputDict = {
        'interpolatedChannelsNumbers':interpolatedChannelsNumbers,
        'stillNoisyChannelsNumbers':stillNoisyChannelsNumbers,
        'noisy_stats_original' : prep.noisy_channels_original,
        'noisy_stats_before_interpolation' : prep.noisy_channels_before_interpolation,
        'noisy_stats_after_interpolation' : prep.noisy_channels_after_interpolation,
        'interpolatedChannels' : prep.interpolated_channels,
        'stillNoisyChannels' : prep.still_noisy_channels
        }
        dummy_str = 'interpolated channels:' + ', '.join(map(str, interpolatedChannelsNumbers))
        print(dummy_str,flush=True)
        send(dummy_str,p_input)
        logger.info(dummy_str)

        dummy_str = 'still noisy channels:' + ', '.join(map(str, stillNoisyChannelsNumbers))
        print(dummy_str,flush=True)
        send(dummy_str,p_input)
        logger.info(dummy_str)
        
        if save_PREP:
            # delete None keys to be able to save
            filtered = {k: v for k, v in outputDict.items() if (v is not None)}
            outputDict.clear()
            outputDict.update(filtered)
            #sio_savemat(prep_dir+'.mat',outputDict)
            #save_json(outputDict,prep_dir+'.json')

        try:
            if save_PREP:
                with open(os_join(prep_path , title + '_interpolated.csv'),"a",newline='') as csvfile:
                    writer = csv_writer(csvfile, delimiter=',')
                    writer.writerow(interpolatedChannelsNumbers)
                with open(os_join(prep_path , title +'_stillNoisy.csv'),"a",newline='') as csvfile:
                    writer = csv_writer(csvfile, delimiter=',')
                    writer.writerow(stillNoisyChannelsNumbers)
            # add data to database
            current_dict = { \
                    'interpolatedChannels' : prep.interpolated_channels,
                    'stillNoisyChannels' : prep.still_noisy_channels,
                    'interpolatedChannelsNumbers':interpolatedChannelsNumbers,
                    'stillNoisyChannelsNumbers':stillNoisyChannelsNumbers,
                    'noisy_stats_original' : prep.noisy_channels_original,
                    'noisy_stats_before_interpolation' : prep.noisy_channels_before_interpolation,
                    'noisy_stats_after_interpolation' : prep.noisy_channels_after_interpolation,
                    'path':prep_path,
                    'filename':prep_name,
                    'resample':resample,
                    'extension':['fif','mat'],
                    'saved':save_PREP,
                    'time':time_prep,
                    'params':prep_params,
                    'multitaper_filter':line_freqs,
                    'date':currentDT.strftime("%Y-%m-%d__%H_%M_%S"),
                    'version':prep_version
                    }
            update_record_derivative(daset,label,session,task,'prep',current_dict,logger,p_input)
            save_json(current_dict,prep_dir+'.json')
        except Exception:
            dummy_str = 'Couldnt save interpolated and still noisy channels for ' +file_name+ext
            print(dummy_str,flush=True)
            send(dummy_str,p_input)
            logger.info(dummy_str)
            trace = format_exc()
            logger.info(trace)
    else:
        dummy_str = 'PREP file for ' +file_name+ext +' already existed and it will be used.'
        print(dummy_str,flush=True)
        send(dummy_str,p_input)
        logger.info(dummy_str)


    # HP ICA

    dummy_str = 'Attempting ICA, this may take a while...'
    send(dummy_str,p_input)

    title = file_name + '_' +resTag+str(int(resample)) + '_' + prep_version

    raw = read_raw_fif(os_join(prep_path , title + '_raw.fif'),preload=True)
    #raw = signal.copy() #for some reason this wont work... , we need to load it from the fif or it wont produce a correct ica -_- ?
    ch_names = raw.ch_names
    # Detrend previous to ICA
    clk_by_stage.tic()
    try:
        l_freq = 1
        raw.filter(l_freq,None,fir_design='firwin')

        # Save HP images

        title = file_name + '_'+resTag+str(int(resample)) + '_' + prep_version + '_' + 'HP'
        if save_img:
            fig = raw.plot(title=title,remove_dc=remove_dc,show=show,block=block,scalings='auto')
            fig.savefig(os_join(img_path, title + '_'+timeTag +'.png'))

            fig = raw.plot_psd(average=True,show=show)
            fig.savefig(os_join(img_path, title + '_'+specTag +'.png'))

            if show:  plt.close('all')
    except Exception:
        dummy_str = 'Couldnt do HP filter to ' + file_name + ext 
        print(dummy_str,flush=True)
        send(dummy_str,p_input)
        logger.info(dummy_str)
        trace = format_exc()
        logger.info(trace)
        return False

    # Set colors for ICA topomaps
    defaultColor = 'seismic'
    colorDict = {'infomax':defaultColor,'alvarouc':defaultColor,'picard':defaultColor,'sklearn':defaultColor,'fastica':defaultColor}

    # If you want different colors for each ICA method override colordict with
    # colorDict = {'infomax':'spring','sklearn':'seismic','alvarouc':'gist_rainbow','fastica':'gnuplot2','picard':'jet'}


    pca_mean = []
    pre_whitener = []
    icaSelect = as_list(ica_version) 

    # If you want to do all ICAs override icaSelect with
    # ['infomax','picard','fastica','alvarouc','sklearn']
    
    # Maybe we should set the model order of the ica
    # IN https://sccn.ucsd.edu/wiki/Chapter_09:_Decomposing_Data_Using_ICA#Issue:_ICA_returns_near-identical_components_with_opposite_polarities
    # is advised to reduce -1 for AVG REF and -1 for each interpolated channel
    # but we have ROBUST AVG REF so maybe sum of all does not equal zero so maybe skip the -1 of the ref

    try:
        for ica_method in icaSelect:
            dummy_str = ica_method
            print(dummy_str,flush=True)
            send(dummy_str,p_input)

            # ICA
            if ica_method == 'infomax' or ica_method == 'picard':
                ica = ICA(random_state=97, method = ica_method, fit_params=dict(extended=True),verbose=True)
            elif ica_method == 'fastica':
                ica = ICA(random_state=97, method = ica_method,verbose=True)

            if ica_method == 'infomax' or ica_method == 'picard' or ica_method == 'fastica':
                icafit = ica.fit(raw,verbose=True)
                A = np.dot(icafit.mixing_matrix_.T[:,:icafit.n_components_],icafit.pca_components_[:icafit.n_components_]).T # see ica.py _pick_sources() Notice @ is matrix multiplication and \ is skip line, also (AB).T = B.T A.T for comparison to get_components()
                W = np.dot(icafit.unmixing_matrix_,icafit.pca_components_[:icafit.n_components_]) # see ica.py _transform()
                S = icafit.get_sources(raw)
                pre_whitener = icafit.pre_whitener_
                pca_mean = icafit.pca_mean_
                S = S._data
                fig = icafit.plot_components(cmap=colorDict[ica_method],show=show)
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
                fig = topomap(A,W,transformer.components_.shape[1],raw.info,cmap=colorDict[ica_method],show=show)

            # Save scalpmaps images for ICA
            title = file_name + '_' +resTag+str(int(resample)) + '_'+prep_version+'_' +'HP'+'_' +ica_method 

            if save_img:
                for i, image in enumerate(fig):
                    image.savefig(os_join(img_path, title+  '_'+'scalpmap'+'_'+str(i) + '.png'))

            if show:  plt.close('all')

            # Save sources images
            title = file_name + '_'+resTag+str(int(resample)) + '_' + prep_version +'_' +'HP'+'_' +ica_method 
            ica_name = title
            
            sources,fig = scrollPlot(S,raw.info['sfreq'],title=title,show=show,block=block,returnSig=True,remove_dc=remove_dc)

            if save_img:
                fig.savefig(os_join(img_path, title + '_'+timeTag +'.png'))

                fig = sources.plot_psd(average=True,show=show)
                fig.savefig(os_join(img_path, title + '_'+specTag +'.png'))

            if show:  plt.close('all')

            # Save ICA matrices
            outputDict = {'A':A,'W':W,'S':S}

            if ica_method in ['infomax','fastica','picard']:
                outputDict.update({'pca_mean':pca_mean,'pre_whitener':pre_whitener})
            
            if save_HPica:
                # delete None keys to be able to save
                filtered = {k: v for k, v in outputDict.items() if (v is not None)}
                outputDict.clear()
                outputDict.update(filtered)
                sio_savemat(os_join(HPica_path , title +'.mat'),outputDict)
                sources.save(os_join(HPica_path , title + '_raw.fif'),overwrite=True)
            
            time_HPica = clk_by_stage.tocvalue()
            # add data to database
            current_dict = { \
            'path':HPica_path,
            'filename':ica_name,
            'resample':resample,
            'saved': save_HPica,
            'extension':['fif','mat'],
            'l_freq':l_freq,
            'prep':prep_version,
            'time':time_HPica,
            'date':currentDT.strftime("%Y-%m-%d__%H_%M_%S"),
            'filter':'highpass-before',
            'version':ica_version
            }
            #update_task_result(daset,subs[index]['_id'],sessions[index],tasks[index],current_dict,'ica')
            update_record_derivative(daset,label,session,task,'ica',current_dict,logger,p_input)
            save_json(current_dict,os_join(HPica_path , title +'.json'))
    except Exception:
        dummy_str = 'Couldnt do ICA for ' + file_name + ext 
        print(dummy_str,flush=True)
        send(dummy_str,p_input)
        logger.info(dummy_str)
        trace = format_exc()
        logger.info(trace)
        return False

    # WICA LP
    dummy_str = 'Wavelet Filtering.'
    send(dummy_str,p_input)

    clk_by_stage.tic()
    try:
        for ica_method in icaSelect:
            dummy_str = ica_method
            #print(dummy_str,flush=True)
            #send(dummy_str,p_input)
            title = file_name + '_' +resTag+str(int(resample)) + '_'+prep_version+'_' +'HP'+'_' +ica_method
            W_unmixing = W
            A_mixing = A
            sources = S
            sourcesRaw,fig = scrollPlot(sources,raw.info['sfreq'],returnSig=True, block=block,show=show,remove_dc=remove_dc)
            if show:  plt.close('all')

            # Epoch Segmentation
            sources_epoch,_ = format_data(sources,raw.info['sfreq'],5) # paper de Ximena: 2s , pacho 5s

            # wICA
            components = np.array(list(range(sources.shape[0])))
            sources_wica,_= w_ica_matlab(sources_epoch,components)
            sources_wica = np.reshape(sources_wica,(sources.shape[0],sources_wica.shape[1]*sources_wica.shape[2]),order='F')

            # Save wICA images in source space
            title = file_name + '_'+resTag+str(int(resample)) + '_' + prep_version +'_' +'HP'+'_' +ica_method  +'_' + 'wica'

            
            sources_wica,fig = scrollPlot(sources_wica,raw.info['sfreq'],returnSig=True,show=show,block=block,remove_dc=remove_dc)
            if save_img:
                fig.savefig(os_join(img_path, title + '_'+timeTag +'.png'))

                fig = sources_wica.plot_psd(average=True,show=show)
                fig.savefig(os_join(img_path, title + '_'+specTag +'.png'))
            if show:  plt.close('all')

            # Reconstruct the mixed signals (eeg channels)

            mixed = np.dot(A_mixing,sources_wica._data)
            
            if ica_method in ['infomax','fastica','picard']: #see ica.py _pick_sources()
                pca_mean = pca_mean
                pca_mean = np.reshape(pca_mean,(1,pca_mean.shape[0]),order='F')
                pre_whitener = pre_whitener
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

            # Save wica images in sensor space
            title = file_name + '_'+resTag+str(int(resample)) + '_' + prep_version +'_' +'HP'+'_' +ica_method  +'_' + 'wica' + '_' + 'mixed'
            
            mixedMNE,fig = scrollPlot(mixed,raw.info['sfreq'],returnSig=True,show=show,block=block,remove_dc=remove_dc)

            if save_img:
                fig.savefig(os_join(img_path,title +'_'+timeTag +'.png'))

                fig = mixedMNE.plot_psd(average=True,show=show)
                fig.savefig(os_join(img_path, title + '_'+specTag +'.png'))

            if show:  plt.close('all')

            # LP
            h_freq = 50
            mixedMNE.filter(None,h_freq=50,fir_design='firwin',picks='all')

            title = file_name + '_'+resTag+str(int(resample)) + '_' + prep_version +'_' +'HP'+'_' +ica_method  +'_' + 'wica' + '_' + 'mixed' +'_'+'LP'
            wica_name = title
            if save_img:
                fig = mixedMNE.plot(show=show,block=block,remove_dc=remove_dc,scalings='auto')
                fig.savefig(os_join(img_path, title + '_'+timeTag +'.png'))

                fig = mixedMNE.plot_psd(average=True,show=show)
                fig.savefig(os_join(img_path,  title + '_'+specTag +'.png'))

                if show:  plt.close('all')

            outputDict = {'wicaLP':mixedMNE._data,'wica':sources_wica._data}
            if save_wicaLP:
                mixedMNE.save(os_join(wicaLP_path , title+ '_raw.fif'),overwrite=True)
                # delete None keys to be able to save
                filtered = {k: v for k, v in outputDict.items() if (v is not None)}
                outputDict.clear()
                outputDict.update(filtered)
                #sio_savemat(os_join(wicaLP_path , title+'.mat'),outputDict)
            
            time_wicaLP = clk_by_stage.tocvalue()
            # add data to database
            current_dict = { \
            'path':wicaLP_path,
            'filename':wica_name,
            'resample':resample,
            'saved': save_wicaLP,
            'extension':['fif','mat'],
            'h_freq':h_freq,
            'prep':prep_version,
            'ica':ica_version,
            'time':time_wicaLP,
            'date':currentDT.strftime("%Y-%m-%d__%H_%M_%S"),
            'filter':'lowpass-after',
            'version':'wicaLP'
            }
            #update_task_result(daset,subs[index]['_id'],sessions[index],tasks[index],current_dict,'wica')
            update_record_derivative(daset,label,session,task,'wica',current_dict,logger,p_input)
            save_json(current_dict,os_join(wicaLP_path , title+'.json'))
    except Exception:
        dummy_str = 'Couldnt do wica for: ' + file_name + ext 
        print(dummy_str,flush=True)
        send(dummy_str,p_input)
        logger.info(dummy_str)
        trace = format_exc()
        logger.info(trace)
        return False

    # REJECT
    dummy_str = 'Rejecting Bad Epochs.'
    send(dummy_str,p_input)

    clk_by_stage.tic()

    allMethods = []
    try:
        for ica_method in icaSelect: #['infomax','picard','fastica','alvarouc','sklearn']

            title = file_name + '_'+resTag+str(int(resample)) + '_' + prep_version +'_' +'HP'+'_' +ica_method  +'_' + 'wica' + '_' + 'mixed' +'_'+'LP'

            raw = mixedMNE.copy()
            signal,_ = format_data(raw._data,raw.info['sfreq'],5) # paper de Ximena: 2s, pacho 5s
            
            epochInfo = create_info(raw.info['ch_names'], raw.info['sfreq'], ch_types='eeg', verbose=None)
            #(channels, samples, trials) to  (n_epochs, n_channels, n_times)
            rawepochs = EpochsArray(signal.transpose(2,0,1),epochInfo)
            if save_reject:
                rawepochs.save(os_join(reject_path, title+'_before_reject'+'-epo.fif'), overwrite=True)

            total_epochs = signal.shape[2]
            epochs = total_epochs
            dummy_str = 'total epochs:'+str(total_epochs)
            print(dummy_str,flush=True)
            send(dummy_str,p_input)
            rejected = 0
            BAD_CHANNEL_PERCENTAGE = 10
            # reject epochs
            logger.info('Epoch Rejection For ' + file_name + ext)
            try:
                rej_matrix = [0]*4
                rej_vector = [0]*4
                criteria_labels = ['kurtosis','amplitude','trend','spectrum','total']

                rejtrend_= 0
                rejkurt_ = 0
                spectrumthresh_ = 0
                eegthresh_ = 0
                electrodes = (0,signal.shape[0])
                rej_matrix[2],rej_vector[2] = rejtrend(signal,raw.info['sfreq'],50,0.3,bad_channel_percentage=BAD_CHANNEL_PERCENTAGE)
                #rejM,rej = rejtrend(signal,50,0.3)
                # DO NOTE WINSIZE (pointrange) not implemented in our rejtrend
                #signal = rejection(signal,electrodes,rej)
                rejtrend_ = signal.shape[2] - np.sum(rej_vector[2])
                dummy_str ='rejtrend:'+str(rejtrend_)
                print(dummy_str,flush=True)
                #send(dummy_str,p_input)
                logger.info(dummy_str)
                #epochs = signal.shape[2]
                #rejected = total_epochs - epochs
                kurt, rej_matrix[0], rej_vector[0] = rejkurt(signal,None,5,bad_channel_percentage=BAD_CHANNEL_PERCENTAGE)
                #kurt,rejM,rej = rejkurt(signal,5,[],0)
                #signal = rejection(signal,electrodes,rej)
                rejkurt_ = signal.shape[2] - np.sum(rej_vector[0])
                dummy_str ='rejkurt:'+str(rejkurt_)
                print(dummy_str,flush=True)
                #send(dummy_str,p_input)
                logger.info(dummy_str)

                #epochs = signal.shape[2]
                #rejected = total_epochs - epochs
                spec,rej_matrix[3],rej_vector[3] = spectrumthresh(signal,-35,35,bad_channel_percentage=BAD_CHANNEL_PERCENTAGE)
                #spec,rejM,rej = spectrumthresh(signal,[-35,35])
                #signal = rejection(signal,electrodes,rej)
                spectrumthresh_ = signal.shape[2] - np.sum(rej_vector[3])
                dummy_str ='spectrumthresh:'+str(spectrumthresh_)
                print(dummy_str,flush=True)
                #send(dummy_str,p_input)
                logger.info(dummy_str)
                #epochs = signal.shape[2]
                #rejected = total_epochs - epochs

                #rejM,rej = eegthresh(signal,electrodes,-80,80)
                rej_matrix[1],rej_vector[1] = eegthresh(signal,electrodes,-80,80,bad_channel_percentage=BAD_CHANNEL_PERCENTAGE)
                # signal = rejection(signal,electrodes,rej) 
                eegthresh_ = signal.shape[2] - np.sum(rej_vector[1])
                dummy_str ='eegthresh:'+str(eegthresh_)
                print(dummy_str,flush=True)
                #send(dummy_str,p_input)
                logger.info(dummy_str)
                final_vector = np.stack(rej_vector,axis=-1)
                final_vector = np.prod(final_vector,axis=-1)
                rejected = signal.shape[2] - np.sum(final_vector)
                signal = rejection(signal,electrodes,final_vector)
                epochs = signal.shape[2]
                for jj,matrix in enumerate(rej_matrix):
            
                    matrix_file = os_join(reject_path, title+'_'+"rejection_matrix"+'_'+criteria_labels[jj]+'.csv')
                    np.savetxt(matrix_file, matrix, delimiter=",", fmt='%1.2f')

                    vector = rej_vector[jj]
                    vector_file = os_join(reject_path, title+'_'+"rejection_vector"+'_'+criteria_labels[jj]+'.csv')
                    np.savetxt(vector_file, vector, delimiter=",", fmt='%1.2f')

                    dummy = {'matrix_file':matrix_file,'vector_file':vector_file,'eeg_file':os_join(reject_path, title+'_before_reject'+'-epo.fif')}
                    jsonfile = os_join(reject_path, title+'_'+'pointer'+'_'+criteria_labels[jj]+".json")
                    save_json(dummy,jsonfile)


            except:
                dummy_str ='No epoch survived'
                print(dummy_str,flush=True)
                send(dummy_str,p_input)
                logger.info(dummy_str)
                rejected = total_epochs

            dummy_str = 'Total Rejected: ' + str(rejected)
            print(dummy_str,flush=True)
            send(dummy_str,p_input)
            logger.info(dummy_str)

            time_reject = clk_by_stage.tocvalue()
            
            # Power
            dummy_str = 'Calculating power for channels.'
            send(dummy_str,p_input)

            if save_power: # this if should be deeper in the nest, here should always be true
                try:
                    if signal.shape[2] >= 1:
                        clk_by_stage.tic()
                        cpot_d = np.zeros(signal.shape[0])
                        cpot_t = np.zeros(signal.shape[0])
                        cpot_a1 = np.zeros(signal.shape[0])
                        cpot_a2 = np.zeros(signal.shape[0])
                        cpot_a = np.zeros(signal.shape[0])
                        cpot_b = np.zeros(signal.shape[0])
                        cpot_g = np.zeros(signal.shape[0])
                        iaf_parameter = np.zeros(signal.shape[0])

                        # Save spectrum power image
                        # simplify title for software
                        #title = file_name + '_'+resTag+str(int(resample)) + '_' + prep_version +'_' +'HP'+'_' +ica_method  +'_' + 'wica' + '_' + 'mixed' +'_'+'LP' + '_' + 'reject'
                        title = file_name
                        signalCont = np.reshape(signal,(signal.shape[0],signal.shape[1]*signal.shape[2]),order='F')
                        signalContRaw = createRaw(signalCont,raw.info['sfreq'])
                        signalContRaw.save(os_join(power_path , title + '_electrodes_raw.fif'),overwrite=True)

                        if save_img:
                            fig = signalContRaw.plot_psd(average=True,show=show,fmax=50)
                            fig.savefig(os_join(img_path,  title + '_' + 'power'+'_'+specTag +'.png'))
                            if show:  plt.close('all')
                        power_name = title
                        # save_power, this is the mechanism to check if a file has already been processed so it will be True always for now.
                        with open(os_join(power_path , title + '_electrodesPower.csv'),"w",newline='') as csvfile:
                            writer = csv_writer(csvfile, delimiter=',')
                            for chan in np.array(list(range(signal.shape[0]))):
                                cpot_d[chan], cpot_t[chan], cpot_a1[chan], cpot_a2[chan], cpot_a[chan], cpot_b[chan], cpot_g[chan], iaf_parameter[chan] = qeeg_psd_chronux(signal[chan,:,:],raw.info['sfreq'])

                                # For saving individual channels spectrogram
                                #signalContChan = np.reshape(signalCont[chan,:],(1,-1),'F')
                                #signalContRawChan = createRaw(signalContChan,raw.info['sfreq'])
                                # if save_img:
                                #     fig = signalContRawChan.plot_psd(average=False,show=show,fmax=50)
                                #     fig.savefig(os_join(img_path, title + '_' + 'power'+'_' + '_'+'chan'+str(int(chan))+'_'+specTag +'.png'))
                                #     if show:  plt.close('all')
                                
                                writer.writerow([cpot_d[chan],cpot_t[chan],cpot_a1[chan],cpot_a2[chan], cpot_b[chan],cpot_g[chan]])
                        time_power = clk_by_stage.tocvalue()
                        # add data to database
                        current_dict = { \
                        'path':power_path,
                        'filename':power_name,
                        'resample':resample,
                        'saved': save_reject,
                        'extension':['mat'],
                        'prep':prep_version,
                        'ica':ica_version,
                        'wica':'wicaLP',
                        'reject':'reject',
                        'delta':cpot_d.tolist(),
                        'theta':cpot_t.tolist(),
                        'alpha':cpot_a.tolist(),
                        'alpha1':cpot_a1.tolist(),
                        'alpha2':cpot_a2.tolist(),
                        'beta':cpot_b.tolist(),
                        'gamma':cpot_g.tolist(),
                        'iaf_parameter':iaf_parameter.tolist(),
                        'time':time_power,
                        'date':currentDT.strftime("%Y-%m-%d__%H_%M_%S"),
                        'channels':ch_names
                        }
                        print(ch_names)
                        #update_task_result(daset,subs[index]['_id'],sessions[index],tasks[index],current_dict,'power')
                        update_record_derivative(daset,label,session,task,'power',current_dict,logger,p_input)
                        save_json(current_dict,os_join(power_path , title + '_electrodesPower.json'))
                        if spatial_filter is not None:
                            dummy_str = 'Spatial Filtering.'
                            send(dummy_str,p_input)

                            try:
                                ics = spatial_filter @ signalCont
                                ics_epoch,_ = format_data(ics,raw.info['sfreq'],5) # paper de Ximena: 2s, pacho 5s
                                
                                dummy_str = 'Calculating components power.'
                                send(dummy_str,p_input)

                                icpot_d = np.zeros(spatial_filter.shape[0])
                                icpot_t = np.zeros( spatial_filter.shape[0])
                                icpot_a1 = np.zeros(spatial_filter.shape[0])
                                icpot_a2 = np.zeros(spatial_filter.shape[0])
                                icpot_a = np.zeros( spatial_filter.shape[0])
                                icpot_b = np.zeros( spatial_filter.shape[0])
                                icpot_g = np.zeros( spatial_filter.shape[0])
                                ic_iaf_parameter = np.zeros(spatial_filter.shape[0])
                                # Save images
                                # simplify title for deploy
                                # title = file_name + '_'+resTag+str(int(resample)) + '_' + prep_version +'_' +'HP'+'_' +ica_method  +'_' + 'wica' + '_' + 'mixed' +'_'+'LP' + '_' + 'reject' +'_'+'spatial_filter'
                                title = file_name
                                ics_name = title
                                icsRaw = createRaw(ics,raw.info['sfreq'])
                                
                                if save_img:
                                    fig = icsRaw.plot(show=show,block=block,remove_dc=remove_dc,scalings='auto')
                                    fig.savefig(os_join(img_path, title + '_'+timeTag +'.png'))
                                    fig = icsRaw.plot_psd(average=True,show=show)
                                    fig.savefig(os_join(img_path,  title + '_'+specTag +'.png'))
                                    if show:  plt.close('all')

                                # save_power, this is the mechanism to check if a file has already been processed so it will be True always for now.
                                with open(os_join(ics_path , title + '_componentsPower.csv'),"w",newline='') as csvfile: # 
                                    writer = csv_writer(csvfile, delimiter=',')
                                    for chan in np.array(list(range(spatial_filter.shape[0]))):
                                        icpot_d[chan], icpot_t[chan], icpot_a1[chan], icpot_a2[chan], icpot_a[chan], icpot_b[chan], icpot_g[chan], ic_iaf_parameter[chan] = qeeg_psd_chronux(ics_epoch[chan,:,:],raw.info['sfreq'])
                                        writer.writerow([icpot_d[chan],icpot_t[chan],icpot_a1[chan],icpot_a2[chan],icpot_b[chan],icpot_g[chan]])

                                icsRaw.save(os_join(ics_path , title + '_components_raw.fif'),overwrite=True)

                                current_dict = { \
                                'path':ics_path,
                                'filename': ics_name,
                                'resample':resample,
                                'saved': True,
                                'extension':['csv','fif'],
                                'prep':prep_version,
                                'ica':ica_version,
                                'wica':'wicaLP',
                                #'spatial_filter': spatial_filter,
                                'reject':'reject',
                                'delta':icpot_d.tolist(),
                                'theta':icpot_t.tolist(),
                                'alpha':icpot_a.tolist(),
                                'alpha1':icpot_a1.tolist(),
                                'alpha2':icpot_a2.tolist(),
                                'beta':icpot_b.tolist(),
                                'gamma':icpot_g.tolist(),
                                'iaf_parameter':ic_iaf_parameter.tolist(),
                                'date':currentDT.strftime("%Y-%m-%d__%H_%M_%S")
                                }
                                #update_task_result(daset,subs[index]['_id'],sessions[index],tasks[index],current_dict,'reject')
                                update_record_derivative(daset,label,session,task,'ic_activations',current_dict,logger,p_input)
                                save_json(current_dict,os_join(ics_path , title + '_componentsPower.json'))

                            except Exception:
                                dummy_str = 'Couldnt apply spatial filter for : ' + file_name + ext 
                                print(dummy_str,flush=True)
                                send(dummy_str,p_input)
                                logger.info(dummy_str)
                                trace = format_exc()
                                logger.info(trace)
                                
                except Exception:
                    dummy_str = 'Couldnt save powers csv for : ' + file_name + ext 
                    print(dummy_str,flush=True)
                    send(dummy_str,p_input)
                    logger.info(dummy_str)
                    trace = format_exc()
                    logger.info(trace)
            
            # Save reject results
            title = file_name + '_'+resTag+str(int(resample)) + '_' + prep_version +'_' +'HP'+'_' +ica_method  +'_' + 'wica' + '_' + 'mixed' +'_'+'LP' + '_' + 'reject'
            reject_name = title
            outputDict = {'ica':ica_method,'data':signal,'total_epochs':total_epochs,'rejected_epochs':rejected,'rejtrend':rejtrend_,'rejkurt':rejkurt_,'spectrumthresh':spectrumthresh_,'eegthresh':eegthresh_}
            epochInfo = create_info(raw.info['ch_names'], raw.info['sfreq'], ch_types='eeg', verbose=None)
            #(channels, samples, trials) to  (n_epochs, n_channels, n_times)
            rawepochs = EpochsArray(signal.transpose(2,0,1),epochInfo)
            if save_reject:
                # delete None keys to be able to save
                filtered = {k: v for k, v in outputDict.items() if (v is not None)} #(None,[])
                outputDict.clear()
                outputDict.update(filtered)
                rawepochs.save(os_join(reject_path, title+'-epo.fif'), overwrite=True)
                #sio_savemat(os_join(reject_path, title+'.mat'),outputDict)

            
            # add data to database
            current_dict = { \
            'path':reject_path,
            'filename':reject_name,
            'resample':resample,
            'saved': save_power,
            'extension':['csv'],
            'rejtrend':int(rejtrend_),
            'rejkurt':int(rejkurt_),
            'spectrumthresh':int(spectrumthresh_),
            'eegthresh':int(eegthresh_),
            'total_rejected':int(rejected),
            'original_total_epochs':int(total_epochs),
            'kept_epochs':int(total_epochs - rejected),
            'prep':prep_version,
            'ica':ica_version,
            'wica':'wicaLP',
            'time':time_reject,
            'date':currentDT.strftime("%Y-%m-%d__%H_%M_%S")
            }
            #update_task_result(daset,subs[index]['_id'],sessions[index],tasks[index],current_dict,'reject')
            update_record_derivative(daset,label,session,task,'reject',current_dict,logger,p_input)
            save_json(current_dict,os_join(reject_path, title+'.json'))
            allMethods.append(outputDict)

        # Log rejections of all methods
        for d in allMethods:
            dummy_str = d['ica'] +': rejected '+str(int(d['rejected_epochs'])) + ' of ' + str(int(d['total_epochs'])) + ' epochs.'
            logger.info(dummy_str)
            print(dummy_str,flush=True)
            #send(dummy_str,p_input)
        dummy_str='done!'
        print(dummy_str,flush=True)
        send(dummy_str,p_input)

    except Exception:
        dummy_str = 'Couldnt reject epochs for : ' + file_name + ext 
        print(dummy_str,flush=True)
        send(dummy_str,p_input)
        logger.info(dummy_str)
        trace = format_exc()
        logger.info(trace)
        return False


    update_record_derivative(daset,label,session,task,'preprocessed',True,logger,p_input)
    
    time_full = clk.tocvalue()
    dummy_str = 'Processing took ' + str(time_full) + ' seconds for ' + file_name
    plt.close('all')
    print(dummy_str,flush=True)
    send(dummy_str,p_input)
    return time_full
