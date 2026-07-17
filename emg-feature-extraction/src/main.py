# -*- coding: utf-8 -*-
"""
Created on Wed Sep 17 09:01:01 2025

@author: diego
"""

# -*- coding: utf-8 -*-
"""
Created on Wed Sep 10 09:42:06 2025

@author: omarg
"""

# Importar librerias
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# libreria para cargar subdirectios
from pathlib import Path
import scipy.signal # disenar el filtro
from functools import partial # aplicar el filtrado a los canales
from scipy import fft 
 
#%% Cuerpo principal del codigo
 
# carpeta raiz
craiz = Path('data/EMG Physical Action Data Set')
# definimos el tipo de archivos
        # 'carpeta de sujeto/ {agresiva,normal}'
tarchivos = '*/*/txt/*.txt'
 
 
file_data = []
for file_path in craiz.glob(tarchivos):
    action_folder = file_path.parent.parent
    subject_folder = action_folder.parent
    file_data.append({
        'sujeto' : subject_folder.name,
        'accion' : action_folder.name,
        'filename': file_path.name,
        'full_path': file_path
        })
 
# creamos un dataframe 
df_rutas = pd.DataFrame(file_data)
print(f'Se encontron {len(df_rutas)} archivos!!!')
 
#%% Vamos a cargar el primer archivo agresivo, 
#   del primer sujeto
 
Narchivo = 0
 
primer_sujeto = df_rutas['sujeto'].iloc[Narchivo]
primer_accion = df_rutas['accion'].iloc[Narchivo]
print(primer_sujeto)
print(primer_accion)
 
ruta = df_rutas['full_path'].iloc[Narchivo]
print(ruta)
 
# datos emg crudos
df_raw = pd.read_csv(ruta, sep='\t',header=None)
 
# Frecuencia de muestreo = 1kHz
fs = 1000.0
 
tiempo = np.linspace(0,len(df_raw)/fs,len(df_raw))
 
plt.figure(1)
plt.clf()
for i in range(8):
    plt.subplot(8,1,i+1)
    plt.plot(tiempo,df_raw[i])
    plt.grid(True)
plt.show()
 
#%%  Filtrado 
# Los componentes significativos de EMG
# esta entre 20Hz y 450Hz
# disenar un filtro pasabanda
num_coeff = 101
 
#disenamos el kernel con firwin, parte de SciPy
fir_kernel = scipy.signal.firwin(
    numtaps =  num_coeff,
    cutoff = [20,450],  # frecuencias de corte
    pass_zero  = False, # especificamos un bandpass
    fs = fs,
    window = 'hamming'
    )
 
# aplicamos el filtro de convolucion
convolve_func = partial(
    scipy.signal.convolve,
    in2 = fir_kernel,
    mode = 'same'
    )
 
# Pasamos la funcion partial a todas la senal EMG
df_filt = df_raw.apply(convolve_func,axis = 0)
 
plt.figure(1)
plt.clf()
for i in range(8):
    plt.subplot(8,1,i+1)
    plt.plot(tiempo,df_raw[i],'-ro',tiempo,df_filt[i],'-bx')
    plt.grid(True)
plt.show()
 
#%% Calcular la envolvente
 
# definir el tamano de la ventana
window_ms = 150 # milisegundos
window_samples =  int(fs*(window_ms/1000))
 
# calculamos la envolvente RMS
 
rms_envelope = np.sqrt(
    (df_filt**2)
    .rolling(window=window_samples, center= True)
    .mean()
    )
 
 
plt.figure(2)
plt.clf()
for i in range(8):
    plt.subplot(8,1,i+1)
    plt.plot(tiempo,df_filt[i],'-b',
             tiempo,rms_envelope[i],'-r')
    plt.grid(True)
plt.show()
 
#%% 
df_rms = pd.DataFrame(rms_envelope.fillna(0))
 
 
#%% Histeris = doble umbral
onset_mult = 0.5
offset_mult = 0.01
# calculamos los umbrales
baseline = df_rms[1].iloc[450:700]
baseline_mean = baseline.mean()
baseline_std  = baseline.std()
# calculamos con respecto al baseline
threshold_on = baseline_mean + (baseline_std *onset_mult)
threshold_off = baseline_mean + (baseline_std *offset_mult)
print(f'Promedio = {baseline_mean}')
print(f'umbral on = {threshold_on}')
print(f'umbral off = {threshold_off}')
plt.figure(3)
plt.clf()
plt.plot(tiempo,df_rms[1])
plt.grid(True)
plt.show()
 
#%% creamos la senal de activacion por histeresis
activation = np.zeros_like(df_rms)

for channel in range(8):

    rms_signal = df_rms[channel]
    is_active = False
    for i in range(len(rms_signal)):
        sample = rms_signal.iloc[i]
        # checar ONSET
        if not is_active and sample > threshold_on:
            is_active = True
        elif is_active and sample < threshold_off:
            is_active = False
        #fijamos la bandera de activacion
        if is_active:
            activation[i, channel] = 1

# eventos segmentados por canal            
plt.figure(5)
plt.clf()
for i in range(8):
     plt.subplot(8,1,i+1)
     plt.plot(tiempo,df_filt[i],'-b',
              tiempo,activation[:,i]*2000,'-r')
     plt.grid(True)
plt.show()

# solo conservamos activaciones en canal 2 y 4
df_activation = pd.DataFrame(activation[:,1] + activation[:,3])
plt.figure(4)
plt.clf()
plt.plot(tiempo,df_activation*rms_signal.max(),'-m',
         tiempo,rms_signal,'-b')
plt.show()

# ventanas detectadas de acuerdo a las activaciones en 2 y 4, en todos los canales
plt.figure(6)
plt.clf()
for i in range(8):
     plt.subplot(8,1,i+1)
     plt.plot(tiempo,df_filt[i],'-b',
              tiempo,df_activation*2000,'-r')
     plt.grid(True)
plt.show()

#%%
df_activation.rename(columns={df_activation.columns[0]: 'elbowing'}, inplace=True)
# encontrar el inicio de cada evento (where the value goes from 0 to 1)
event_starts = df_activation['elbowing'].diff() ==1
# Con cumsum() creamos un id para cada evento
event_id = event_starts.cumsum()

df_activation['event_id']  = event_id * df_activation['elbowing']

# ============ separamos el dataframe en un disccionario de eventos ============
df_final = df_filt.copy()
df_final['event_id'] = df_activation['event_id']

# eliminamos periodos inactiovos (id = 0)
active_data = df_final[df_final['event_id'] != 0].copy()

# Agrupamos por id
events_dict = {
    event_id: event_df 
    for event_id, event_df in active_data.groupby('event_id')
}

print(f"SE detectaron en total {len(events_dict)} eventos.")


#%% Extracccion de CAracteristicas

all_event_features = []

print(f"Calculating features for {len(events_dict)} events...")

# Recorremos cada evento
for event_id, event_df in events_dict.items():
    
    # creamos un diccionario donde vamos guardando las caracteristicas x evento
    current_event_features = {'event_id': event_id}
    
    # Loop through each EMG channel in the event's DataFrame
    for channel in range(8):
        signal = event_df[channel].values
        n = len(signal)
        
        # 1. --- Calculate RMS Value ---
        rms_val = np.sqrt(np.mean(signal**2))
        current_event_features[f'{channel}_rms'] = rms_val
        
        # --- Frecuencias de Fourier ---
            # Vector de frecuencias
        freqs = fft.fftfreq(n, d=1/fs)
            
            # Power spectrum (squared magnitude of FFT)
        power_spectrum = np.abs(fft.fft(signal))**2
            
            # Solo nos quedamos con el cuadrante positivo de las frecuencias
        positive_freq_mask = freqs > 0
        freqs_pos = freqs[positive_freq_mask]
        power_pos = power_spectrum[positive_freq_mask]
            
            # --- Mean Frequency (MNF) ---
            # frecuencias promedio, pesada por la potencia
        mnf = np.sum(freqs_pos * power_pos) / np.sum(power_pos)
        current_event_features[f'{channel}_mnf'] = mnf
            
            # --- Calculate Median Frequency (MDF) ---
            # The frequency that divides the total power in half
        cumulative_power = np.cumsum(power_pos)
        total_power = np.sum(power_pos)
        median_freq_index = np.where(cumulative_power >= total_power / 2)[0][0]
        mdf = freqs_pos[median_freq_index]
        current_event_features[f'{channel}_mdf'] = mdf
            
    #agregamos las caracteristicas detectadas
    all_event_features.append(current_event_features)

# convertimos la lista en dataframe
features_df = pd.DataFrame(all_event_features)

print("\n--- Dataframe de caracteristicas--")
print(features_df.head())

