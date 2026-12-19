

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import folium
from streamlit_folium import st_folium
from scipy.signal import butter, filtfilt


st.title('Koiran hyppyytys')



# LUETAAN TIEDOSTOT

acc_url = 'https://raw.githubusercontent.com/Jree-byte/SoveltavaMAFYprojekti/main/Linear%20Acceleration.csv'

gps_url = 'https://raw.githubusercontent.com/Jree-byte/SoveltavaMAFYprojekti/main/Location.csv'

acc_df = pd.read_csv(acc_url)
gps_df = pd.read_csv(gps_url)

#  KIIHTYYVYYDEN KOMPONENTIT


st.header('Kiihtyvyyden komponentit')

t = acc_df['Time (s)']

plt.figure(figsize=(15, 5))

plt.plot(t, acc_df['Linear Acceleration x (m/s^2)'], label='x')
plt.plot(t, acc_df['Linear Acceleration y (m/s^2)'], label='y')
plt.plot(t, acc_df['Linear Acceleration z (m/s^2)'], label='z')

plt.title('Kiihtyvyyden komponentit')
plt.xlabel('Aika (s)')
plt.ylabel('Kiihtyvyys (m/s²)')
plt.legend()
plt.grid()

st.pyplot(plt)
plt.close()


# Valitaan analyysiin sopiva komponentti
# Valinta tehdään yllä olevien kuvaajien perusteella

acc_col = 'Linear Acceleration z (m/s^2)'

s = acc_df[acc_col]

st.write('Analyysiin valittu komponentti:', acc_col)



#  KIIHTYYVYYDEN SUODATUS


st.header('Kiihtyvyyden suodatus')

# Näytteenottotaajuus
T = np.max(t) - np.min(t)
n = len(t)

f_s = n / T
nyq = f_s / 2

order = 3
cutoff = 1 / 0.4

# Butterworth-suodatin
def butter_lowpass_filter(data, cutoff, fs, nyq, order):
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = filtfilt(b, a, data)
    return y


# Suodatetaan kiihtyvyysdata
acc_df['acc_filt'] = butter_lowpass_filter(
    s, cutoff, f_s, nyq, order
)


# Piirretään alkuperäinen ja suodatettu data
plt.figure(figsize=(15, 5))

plt.plot(t, s, label='Alkuperäinen')
plt.plot(t, acc_df['acc_filt'], label='Suodatettu')

plt.title('Alkuperäinen ja suodatettu kiihtyvyysdata')
plt.xlabel('Aika (s)')
plt.ylabel('Kiihtyvyys (m/s²)')
plt.axis([0, 20, -5, 5])
plt.legend()
plt.grid()

st.pyplot(plt)
plt.close()



# ASKELMÄÄRÄ SUODATETUSTA DATASTA


st.header('Suodatettu kiihtyvyysdatan z-komponentti')

# Peräkkäisten arvojen erotus
acc_df['acc_diff'] = acc_df['acc_filt'].diff()

nollat_ylitykset = 0
huiput = 0

for i in range(n - 1):

    if acc_df['acc_diff'].iloc[i] / acc_df['acc_diff'].iloc[i+1] < 0:
        huiput = huiput + 1

    if acc_df['acc_filt'].iloc[i] / acc_df['acc_filt'].iloc[i+1] < 0:
        nollat_ylitykset = nollat_ylitykset + 1


steps_filtered = int(huiput / 2)
steps_zero = int(nollat_ylitykset / 2)


# Piirretään suodatettu data
plt.figure(figsize=(15, 5))

plt.plot(t, acc_df['acc_filt'])

plt.title('Suodatettu kiihtyvyysdata')
plt.xlabel('Aika (s)')
plt.ylabel('Kiihtyvyys (m/s²)')
plt.xlim(0, 65)
plt.grid()

st.pyplot(plt)
plt.close()






# Käytetään suodatettua kiihtyvyysdataa
signal = acc_df['acc_filt']

signal = signal - np.mean(signal)

N = len(signal)
dt = T / N

fourier = np.fft.fft(signal, N)
psd = fourier * np.conj(fourier) / N
freq = np.fft.fftfreq(N, dt)

L = np.arange(1, int(np.floor(N/2)))

f_max = freq[L][psd[L] == np.max(psd[L])][0]

steps_fourier = f_max * T





#  TEHOSPEKTRITIHEYS


st.header('Tehospektritiheys')

plt.figure(figsize=(15, 5))

plt.plot(freq[L], psd[L].real)

plt.xlim(0, 5)
plt.title('Valitun kiihtyvyyskomponentin tehospektritiheys')
plt.xlabel('Taajuus (Hz)')
plt.ylabel('Teho')
plt.grid()

st.pyplot(plt)
plt.close()



# GPS-DATAN KÄSITTELY


st.header('GPS-analyysi')

# Poistetaan epätarkat GPS-havainnot
if 'Horizontal Accuracy (m)' in gps_df.columns:
    gps_df = gps_df[gps_df['Horizontal Accuracy (m)'] < 6]

gps_df = gps_df.sort_values('Time (s)')
gps_df = gps_df.reset_index(drop=True)

# Haversinen kaava
R = 6371000

lat = np.radians(gps_df['Latitude (°)'])
lon = np.radians(gps_df['Longitude (°)'])

lat_prev = lat.shift(1)
lon_prev = lon.shift(1)

dlat = lat - lat_prev
dlon = lon - lon_prev

a = (
    np.sin(dlat / 2)**2
    + np.cos(lat_prev) * np.cos(lat)
    * np.sin(dlon / 2)**2
)

c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

gps_df['distance_m'] = R * c

# Aikavälit
time_diff = gps_df['Time (s)'].diff()

# Nopeus
gps_df['velocity_mps'] = gps_df['distance_m'] / time_diff

# Kokonaismatka ja keskinopeus
total_distance = gps_df['distance_m'].sum()

gps_duration = (
    gps_df['Time (s)'].iloc[-1]
    - gps_df['Time (s)'].iloc[0]
)

average_speed = total_distance / gps_duration



#  ASKELPITUUS


step_length = total_distance / steps_filtered



#  TULOKSET


st.header('Tulokset')

st.write(
    'Askelmäärä suodatetusta kiihtyvyysdatasta:',
    steps_filtered,
    'askelta'
)

st.write(
    'Askelmäärä Fourier-analyysin perusteella:',
    round(steps_fourier),
    'askelta'
)

st.write(
    'Keskinopeus:',
    round(average_speed, 2),
    'm/s'
)

st.write(
    'Kuljettu matka:',
    round(total_distance / 1000, 2),
    'km'
)

st.write(
    'Askelpituus:',
    round(step_length * 100),
    'cm'
)



#  REITTIKARTTA


st.header('Reittisi kartalla')

start_lat = gps_df['Latitude (°)'].mean()
start_long = gps_df['Longitude (°)'].mean()

my_map = folium.Map(
    location=[start_lat, start_long],
    zoom_start=15
)

folium.PolyLine(
    locations=gps_df[['Latitude (°)', 'Longitude (°)']],
    color='blue',
    weight=3.5,
    opacity=1
).add_to(my_map)

st_map = st_folium(my_map, width=900, height=650)
