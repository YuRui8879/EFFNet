import os
import re
import ast
import numpy as np

feature_keys = ['VentricularRate', 'PQInterval', 'PDuration', 'QRSDuration', 
'QTInterval', 'QTCInterval', 'PAxis', 'RAxis', 'TAxis', 
'nBeats', 'PAmplitude_I', 'PAmplitude_II', 
'PAmplitude_III', 'PAmplitude_aVR', 'PAmplitude_aVL', 
'PAmplitude_aVF', 'PAmplitude_V1', 'PAmplitude_V2', 'PAmplitude_V3', 
'PAmplitude_V4', 'PAmplitude_V5', 'PAmplitude_V6', 'P1Amplitude_I', 
'P1Amplitude_II', 'P1Amplitude_III', 'P1Amplitude_aVR', 'P1Amplitude_aVL', 
'P1Amplitude_aVF', 'P1Amplitude_V1', 'P1Amplitude_V2', 'P1Amplitude_V3', 
'P1Amplitude_V4', 'P1Amplitude_V5', 'P1Amplitude_V6', 'QAmplitude_I', 
'QAmplitude_II', 'QAmplitude_III', 'QAmplitude_aVR', 'QAmplitude_aVL', 
'QAmplitude_aVF', 'QAmplitude_V1', 'QAmplitude_V2', 'QAmplitude_V3', 
'QAmplitude_V4', 'QAmplitude_V5', 'QAmplitude_V6', 'QDuration_I', 
'QDuration_II', 'QDuration_III', 'QDuration_aVR', 'QDuration_aVL',
'QDuration_aVF', 'QDuration_V1', 'QDuration_V2', 'QDuration_V3',
'QDuration_V4', 'QDuration_V5', 'QDuration_V6', 'RAmplitude_I',
'RAmplitude_II', 'RAmplitude_III', 'RAmplitude_aVR', 'RAmplitude_aVL', 
'RAmplitude_aVF', 'RAmplitude_V1', 'RAmplitude_V2', 'RAmplitude_V3', 
'RAmplitude_V4', 'RAmplitude_V5', 'RAmplitude_V6', 'RDuration_I', 
'RDuration_II', 'RDuration_III', 'RDuration_aVR', 'RDuration_aVL', 
'RDuration_aVF', 'RDuration_V1', 'RDuration_V2', 'RDuration_V3', 
'RDuration_V4', 'RDuration_V5', 'RDuration_V6', 'SAmplitude_I', 
'SAmplitude_II', 'SAmplitude_III', 'SAmplitude_aVR', 'SAmplitude_aVL', 
'SAmplitude_aVF', 'SAmplitude_V1', 'SAmplitude_V2', 'SAmplitude_V3',
'SAmplitude_V4', 'SAmplitude_V5', 'SAmplitude_V6', 'SDuration_I', 
'SDuration_II', 'SDuration_III', 'SDuration_aVR', 'SDuration_aVL', 
'SDuration_aVF', 'SDuration_V1', 'SDuration_V2', 'SDuration_V3',
'SDuration_V4', 'SDuration_V5', 'SDuration_V6', 'R1Amplitude_I', 
'R1Amplitude_II', 'R1Amplitude_III', 'R1Amplitude_aVR', 
'R1Amplitude_aVL', 'R1Amplitude_aVF', 'R1Amplitude_V1', 
'R1Amplitude_V2', 'R1Amplitude_V3', 'R1Amplitude_V4', 'R1Amplitude_V5',
'R1Amplitude_V6', 'R1Duration_I', 'R1Duration_II', 'R1Duration_III', 
'R1Duration_aVR', 'R1Duration_aVL', 'R1Duration_aVF', 'R1Duration_V1',
'R1Duration_V2', 'R1Duration_V3', 'R1Duration_V4', 'R1Duration_V5', 
'R1Duration_V6', 'S1Amplitude_I', 'S1Amplitude_II', 'S1Amplitude_III', 
'S1Amplitude_aVR', 'S1Amplitude_aVL', 'S1Amplitude_aVF', 'S1Amplitude_V1', 
'S1Amplitude_V2', 'S1Amplitude_V3', 'S1Amplitude_V4', 'S1Amplitude_V5', 
'S1Amplitude_V6', 'JAmplitude_I', 'JAmplitude_II', 'JAmplitude_III', 
'JAmplitude_aVR', 'JAmplitude_aVL', 'JAmplitude_aVF', 'JAmplitude_V1', 
'JAmplitude_V2', 'JAmplitude_V3', 'JAmplitude_V4', 'JAmplitude_V5', 
'JAmplitude_V6', 'JXAmplitude_I', 'JXAmplitude_II', 'JXAmplitude_III',
'JXAmplitude_aVR', 'JXAmplitude_aVL', 'JXAmplitude_aVF', 'JXAmplitude_V1', 
'JXAmplitude_V2', 'JXAmplitude_V3', 'JXAmplitude_V4', 'JXAmplitude_V5',
'JXAmplitude_V6', 'JXEAmplitude_I', 'JXEAmplitude_II', 'JXEAmplitude_III', 
'JXEAmplitude_aVR', 'JXEAmplitude_aVL', 'JXEAmplitude_aVF', 'JXEAmplitude_V1',
'JXEAmplitude_V2', 'JXEAmplitude_V3', 'JXEAmplitude_V4', 'JXEAmplitude_V5', 
'JXEAmplitude_V6', 'TAmplitude_I', 'TAmplitude_II', 'TAmplitude_III', 
'TAmplitude_aVR', 'TAmplitude_aVL', 'TAmplitude_aVF', 'TAmplitude_V1', 
'TAmplitude_V2', 'TAmplitude_V3', 'TAmplitude_V4', 'TAmplitude_V5', 
'TAmplitude_V6', 'T1Amplitude_I', 'T1Amplitude_II', 'T1Amplitude_III', 
'T1Amplitude_aVR', 'T1Amplitude_aVL', 'T1Amplitude_aVF', 'T1Amplitude_V1', 
'T1Amplitude_V2', 'T1Amplitude_V3', 'T1Amplitude_V4', 'T1Amplitude_V5', 
'T1Amplitude_V6']

def loadgirtxt(fname):
    if '.dat' in fname[-5::].lower() or  '.med' in fname[-5::].lower(): 
        record = fname[0:-4]
    else:
        record = fname
    fname = record +'.txt'

    if not os.path.exists(fname):
        return None, None

    try:
        fp = open(fname,encoding='utf-8')
        a = fp.read()
        a = a.replace('nan','None')
        dictionary = ast.literal_eval(a)  
        fp.close()

        conclusion = dictionary['conclusion']

        MeasureValue = np.zeros(len(feature_keys))
        for i,key in enumerate(feature_keys):
            if key in dictionary:
                MeasureValue[i] = dictionary[key]
    except:
        conclusion = None
        MeasureValue = None

    return conclusion, MeasureValue

def loadmithea(fname):
    head = {}
    if '.dat' in fname[-5::].lower() or  '.hea' in fname[-5::].lower(): 
        record = fname[0:-4]
    else:
        record = fname
    fname = record +'.hea'

    if os.path.exists(fname):
        fp = open(fname,encoding='gbk')
        m = 1
        while True:
            line = fp.readline()            
            if not line:
                break
            if m == 1:
                a = line.split()
                head['nchan'] = int(a[1])
                head['fs'] = int(a[2])
                head['nSmp'] = int(a[3])
                head['gain'] = []
                head['units'] = []
                head['ad'] = []
                head['name'] = []

            if '#' not in line:    
                if m > 1 & m < head['nchan']:
                    a = line.split() 
                    b = re.findall(r"\d+\.?\d*", a[2])         
                    head['ad'].append(float(a[1]))
                    head['gain'].append(float(b[0]))
                    if '/' in a[2]:
                        z = a[2].split('/')                   
                        head['units'].append(z[1])
                    else:
                        head['units'].append('')
                    head['name'].append(a[-1])
            m = m + 1
    else:
        head = None
    
    return head

def loadmedian(record):

    if '.dat' in record[-5::].lower(): 
        record = record[0:-4]+'.med'
    if '.med' not in record[-5::].lower():
        record = record+'.med'    
    
    if not os.path.exists(record):
        return None
    
    medianwave = np.fromfile(record,dtype = np.short)
    medianwave = np.reshape(medianwave,[-1,12]).T
    return medianwave

def loadmitdat(record,nchan = None,gain = None):
    if '.dat' in record[-5::].lower() or  '.hea' in record[-5::].lower(): 
        record = record[0:-4]

    hea = loadmithea(record)

    if hea is not None:
        if 'ad' in hea:
            if hea['ad'][0] == 32:
                data = np.fromfile(record+'.dat', dtype= np.int32)
            else:
                data = np.fromfile(record+'.dat', dtype= np.int16)
        else:
            data = np.fromfile(record+'.dat', dtype= np.int32)
        if 'nchan' in hea:
            nchan = hea['nchan']    
        data = np.reshape(data[0:hea['nSmp']*nchan],[-1,nchan])
        data = data.astype(np.double)
        for ch in range(data.shape[1]):
            if 'gain' in hea: 
                data[:,ch] =data[:,ch]/hea['gain'][ch]
            else:
                data[:,ch] =data[:,ch]/gain
        hea['name'] = np.array(hea['name'])
        if hea['name'][4]=='aVF':  
            data[:,[4,5]] = data[:,[5,4]]   
            hea['name'][[4,5]] = hea['name'][[5,4]]    
        
        data = data.T*1000
        gain = 1000
        fs = hea['fs']
    else:
        data = None
        gain = None
        hea = None
        fs = None

    return data, fs, gain, hea

