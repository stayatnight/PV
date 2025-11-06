"""
Download real weather (PVGIS) for a given date and location, run pvlib ModelChain
with a CEC module + inverter, and plot AC power, load and net power.

Saves output to pv_real_plot.png and prints deficit statistics and meeting intervals.
"""
import warnings
warnings.filterwarnings('ignore')

import pvlib
from pvlib import location, pvsystem, modelchain
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def download_pvgis_hourly(lat, lon, start_date, end_date, tz='UTC'):
    """Try to download PVGIS hourly data for the date range. Return a DataFrame or raise."""
    try:
        from pvlib.iotools import get_pvgis_hourly
    except Exception:
        # pvlib versions may not expose get_pvgis_hourly; try get_pvgis_tmy as fallback
        get_pvgis_hourly = None

    if 'get_pvgis_hourly' in globals() and get_pvgis_hourly is not None:
        res = get_pvgis_hourly(latitude=lat, longitude=lon, start=start_date, end=end_date, outputformat='json')
        weather = res[0]
        # pvlib returns local time index; ensure tz aware
        if weather.index.tz is None:
            weather = weather.tz_localize(tz)
        return weather
    else:
        # fallback: get TMY (typical meteorological year) - less ideal but available
        try:
            from pvlib.iotools import get_pvgis_tmy
            tmy, meta = get_pvgis_tmy(latitude=lat, longitude=lon)
            # tmy index is hourly and naive UTC-like; localize to provided tz
            if tmy.index.tz is None:
                tmy = tmy.tz_localize(tz)
            # filter to month/day equal to start_date
            s = pd.to_datetime(start_date).tz_convert(tz)
            mask = (tmy.index.month == s.month) & (tmy.index.day == s.day)
            weather = tmy.loc[mask]
            if weather.empty:
                raise RuntimeError('TMY fallback returned no matching day')
            return weather
        except Exception as e:
            raise RuntimeError('Cannot download PVGIS hourly or TMY data: ' + str(e))


def run_real_simulation(
    latitude=-33.8688,
    longitude=151.2093,
    date='2025-11-04',
    load_kw=1.0,
    tz='Australia/Sydney',
):
    # try to download hourly weather for the day
    start = date
    end = date
    print('Downloading PVGIS weather for', date)
    try:
        weather = download_pvgis_hourly(latitude, longitude, start, end, tz=tz)
    except Exception as e:
        print('Error downloading hourly data, falling back to clearsky+TMY-like:', e)
        # fallback: use clearsky + estimated temp
        times = pd.date_range(start=f"{date} 00:00", end=f"{date} 23:59", freq='15min', tz=tz)
        loc = location.Location(latitude, longitude, tz=tz)
        cs = loc.get_clearsky(times)
        weather = cs.rename(columns={'ghi':'ghi','dni':'dni','dhi':'dhi'})
        weather['temp_air'] = 25.0
        weather['wind_speed'] = 2.0

    # Normalize PVGIS columns to what ModelChain expects: ghi,dni,dhi,temp_air,wind_speed
    # PVGIS hourly may have column names 'G(i)' etc; try common names
    cols = { 'ghi':'ghi', 'dni':'dni', 'dhi':'dhi', 'temp_air':'temp_air', 'wind_speed':'wind_speed' }
    df = weather.copy()
    # rename common alternatives
    for alt in ['G(h)', 'G(i)', 'GB(i)', 'G(h)_POA', 'poa_global']:
        if alt in df.columns and 'ghi' not in df.columns:
            df = df.rename(columns={alt:'ghi'})
    for alt in ['DNI', 'dni']:
        if alt in df.columns and 'dni' not in df.columns:
            df = df.rename(columns={alt:'dni'})
    for alt in ['DHI', 'dhi']:
        if alt in df.columns and 'dhi' not in df.columns:
            df = df.rename(columns={alt:'dhi'})
    # temp
    if 'T2m' in df.columns and 'temp_air' not in df.columns:
        df = df.rename(columns={'T2m':'temp_air'})
    # wind
    if 'WS10m' in df.columns and 'wind_speed' not in df.columns:
        df = df.rename(columns={'WS10m':'wind_speed'})

    # fill missing required cols with reasonable defaults
    for c in ['ghi','dni','dhi']:
        if c not in df.columns:
            df[c] = 0.0
    if 'temp_air' not in df.columns:
        df['temp_air'] = 25.0
    if 'wind_speed' not in df.columns:
        df['wind_speed'] = 2.0

    # build site and system using CEC sample module/inverter
    site = location.Location(latitude, longitude, tz=tz)
    cec_mod = pvsystem.retrieve_sam('CECMod')
    cec_inv = pvsystem.retrieve_sam('CECInverter')
    module_name = cec_mod.columns[0]
    inverter_name = cec_inv.columns[0]
    module = cec_mod[module_name]
    inverter = cec_inv[inverter_name]

    system = pvsystem.PVSystem(module_parameters=module, inverter_parameters=inverter,
                               surface_tilt=25, surface_azimuth=180,
                               modules_per_string=10, strings_per_inverter=2)

    # avoid AOI inference issues by disabling AOI losses model for this quick run
    # avoid AOI and temperature inference issues by disabling AOI losses and
    # explicitly setting a temperature model
    mc = modelchain.ModelChain(system, site, aoi_model='no_loss', temperature_model='sapm')

    print('Running ModelChain...')
    mc.run_model(df)

    # get AC power (W) and convert to kW
    try:
        p_ac = mc.results.ac.fillna(0).sum(axis=1) if hasattr(mc.results, 'ac') and isinstance(mc.results.ac, pd.DataFrame) else mc.results.ac
    except Exception:
        # older pvlib versions: mc.ac
        p_ac = getattr(mc.results, 'ac', None)
    if isinstance(p_ac, pd.Series):
        p_ac_kw = p_ac / 1000.0
    elif isinstance(p_ac, pd.DataFrame):
        # if per-inverter columns
        p_ac_kw = p_ac.sum(axis=1) / 1000.0
    else:
        # fallback
        p_ac_kw = pd.Series(0, index=df.index)

    # resample/interpolate to 5min for plotting consistency
    p_ac_kw = p_ac_kw.tz_convert(tz)
    p_ac_5min = p_ac_kw.resample('5min').interpolate()

    load = pd.Series(load_kw, index=p_ac_5min.index)
    net = p_ac_5min - load

    # plot
    plt.figure(figsize=(12,6))
    plt.plot(p_ac_5min.index, p_ac_5min, label='PV AC (kW)')
    plt.plot(load.index, load, label='Load (kW)', linestyle='--')
    plt.plot(net.index, net, label='Net (kW)')
    plt.legend()
    plt.grid(True)
    plt.title(f'PV real-weather simulation {date}')
    plt.tight_layout()
    outpath = 'pv_real_plot.png'
    plt.savefig(outpath, dpi=150)

    # statistics
    deficit_mask = net < 0
    timestep_hours = (p_ac_5min.index[1] - p_ac_5min.index[0]).total_seconds() / 3600.0
    total_deficit_hours = deficit_mask.sum() * timestep_hours
    total_deficit_kwh = (-net[deficit_mask]).sum() * timestep_hours
    max_deficit_kw = (-net).max()

    print('Saved plot to', outpath)
    print('Deficit hours:', total_deficit_hours)
    print('Deficit energy (kWh):', total_deficit_kwh)
    print('Max deficit (kW):', max_deficit_kw)

    # return series for further analysis if needed
    return p_ac_5min, load, net


if __name__ == '__main__':
    p_ac_5min, load, net = run_real_simulation(latitude=-33.8688, longitude=151.2093, date='2025-11-04', load_kw=1.0, tz='Australia/Sydney')
