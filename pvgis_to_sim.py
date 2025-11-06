import requests
import pandas as pd
import pvlib
import numpy as np
import matplotlib.pyplot as plt
from pvlib.location import Location
from datetime import datetime

lat = -33.8688
lon = 151.2093
date = '2025-11-04'
tz = 'Australia/Sydney'
capacity_kw = 2.0
load_kw = 1.0
derate = 0.85
surface_tilt = 25
surface_azimuth = 180

# fetch PVGIS TMY
url = f"https://re.jrc.ec.europa.eu/api/tmy?lat={lat}&lon={lon}&outputformat=json"
print('Requesting PVGIS TMY...')
r = requests.get(url, timeout=20)
r.raise_for_status()
j = r.json()
entries = j['outputs']['tmy_hourly']

# parse into dataframe
rows = []
for e in entries:
    tstr = e.get('time(UTC)') or e.get('time(utc)')
    if not tstr:
        continue
    # format like 20180101:0000
    dt = datetime.strptime(tstr, '%Y%m%d:%H%M')
    row = {
        'dt_utc': pd.Timestamp(dt, tz='UTC'),
        'ghi': e.get('G(h)', None) or e.get('G(h)_POA', None) or e.get('GHI', None),
        'dni': e.get('Gb(n)', None) or e.get('DNI', None),
        'dhi': e.get('Gd(h)', None) or e.get('DHI', None),
        'temp_air': e.get('T2m', None),
        'wind_speed': e.get('WS10m', None),
    }
    rows.append(row)

df = pd.DataFrame(rows)
# convert to target local date by selecting matching month/day and mapping time to 2025-11-04
sel = df[(df['dt_utc'].dt.month == 11) & (df['dt_utc'].dt.day == 4)]
if sel.empty:
    raise RuntimeError('No matching day in PVGIS TMY for month/day 11-04')

# build new index for 2025-11-04 with hours from sel
times_local = []
for ts in sel['dt_utc']:
    # take hour and minute
    h = ts.hour
    m = ts.minute
    newdt = pd.Timestamp(datetime(2025, 11, 4, h, m), tz=tz)
    times_local.append(newdt)

weather = pd.DataFrame({
    'ghi': sel['ghi'].values,
    'dni': sel['dni'].values,
    'dhi': sel['dhi'].values,
    'temp_air': sel['temp_air'].values,
    'wind_speed': sel['wind_speed'].values,
}, index=pd.DatetimeIndex(times_local))

print('Weather sample:')
print(weather.head())

# compute POA
loc = Location(lat, lon, tz=tz)
solpos = loc.get_solarposition(weather.index)
dni_extra = pvlib.irradiance.get_extra_radiation(weather.index)
poa = pvlib.irradiance.get_total_irradiance(
    surface_tilt,
    surface_azimuth,
    solpos['zenith'],
    solpos['azimuth'],
    weather['dni'].values,
    weather['ghi'].values,
    weather['dhi'].values,
    dni_extra=dni_extra,
    model='haydavies',
)
poa_global = poa['poa_global']

# power
p_dc_kw = capacity_kw * (poa_global / 1000.0) * derate
inverter_eff = 0.96
p_ac_kw = p_dc_kw * inverter_eff

# resample to 5min interpolate
p_ac_5 = pd.Series(p_ac_kw, index=weather.index).resample('5min').interpolate()
load_s = pd.Series(load_kw, index=p_ac_5.index)
net = p_ac_5 - load_s
deficit_mask = net < 0
timestep_h = (p_ac_5.index[1] - p_ac_5.index[0]).total_seconds()/3600.0
total_deficit_hours = deficit_mask.sum()*timestep_h
print('Total deficit hours:', total_deficit_hours)
p_ac_5 = pd.Series(p_ac_kw, index=weather.index).resample('5min').interpolate()
load_s = pd.Series(load_kw, index=p_ac_5.index)
net = p_ac_5 - load_s

# Smooth the 5-min series to make the curve less jagged.
# Try Savitzky-Golay if scipy is available (preserves shape), otherwise use rolling mean.
try:
    from scipy.signal import savgol_filter
    # window_length must be odd and less than series length; choose ~55 min window (11 samples of 5min)
    wl = 11 if len(p_ac_5) >= 11 else (len(p_ac_5) // 2 * 2 + 1)
    if wl < 3:
        p_ac_smooth = p_ac_5
    else:
        p_ac_smooth = pd.Series(savgol_filter(p_ac_5.values, window_length=wl, polyorder=2), index=p_ac_5.index)
    smoothing_method = f'savgol(wl={wl})'
except Exception:
    # fallback to centered rolling mean (~25-55 minutes depending on window)
    rw = 5 if len(p_ac_5) >= 5 else 1
    p_ac_smooth = p_ac_5.rolling(window=rw, center=True, min_periods=1).mean()
    smoothing_method = f'rolling_mean(window={rw})'

# recompute net and deficit mask using smoothed PV power
net_smooth = p_ac_smooth - load_s
deficit_mask = net_smooth < 0
timestep_h = (p_ac_5.index[1] - p_ac_5.index[0]).total_seconds()/3600.0
total_deficit_hours = deficit_mask.sum()*timestep_h
print('Total deficit hours (smoothed):', total_deficit_hours)
print('Smoothing method used:', smoothing_method)

# plot
plt.figure(figsize=(12,6))
plt.plot(p_ac_smooth.index, p_ac_smooth, label='PV AC (kW) (smoothed)')
plt.plot(load_s.index, load_s, linestyle='--', label='Load (kW)')
plt.plot(net_smooth.index, net_smooth, label='Net (kW)')
ylim = plt.ylim()
plt.fill_between(net_smooth.index, ylim[0], ylim[1], where=deficit_mask, color='red', alpha=0.12)
plt.legend()
plt.grid(True)
plt.title('PVGIS-based simulation for 2025-11-04 (smoothed)')
plt.tight_layout()
plt.savefig('pv_pvgis_plot_smoothed.png', dpi=150)
print('Saved pv_pvgis_plot_smoothed.png')
