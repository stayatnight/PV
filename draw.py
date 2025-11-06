# -*- coding: utf-8 -*-
"""draw.py - simulate a PV day and plot results.

This script uses pvlib to generate a day's irradiance for a location in
Australia and simulates a 2 kW PV array feeding a 1 kW constant load.
It produces plots for PV voltage, current, and power versus time.
"""

import pvlib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pvlib.location import Location
from scipy.signal import savgol_filter


def simulate_pv_day(
	latitude=-37.8136,
	longitude=144.9631,
	tz='Australia/Melbourne',
	date='2025-11-04',
	capacity_kw=3.0,
	load_kw=1.0,
	derate=0.85,
	surface_tilt=30,
	surface_azimuth=180,
	v_mp_module_default=37.0,
	target_system_voltage=360,
	freq='5min',
):
	"""Simulate PV output for a single day and return a DataFrame.

	Returned columns: poa_global, p_dc_kw, p_ac_kw, v_array, i_array, load_kw, grid_power_kw
	"""

	# time series (local timezone)
	times = pd.date_range(
		start=f"{date} 00:00",
		end=f"{date} 23:59",
		freq=freq,
		tz=tz,
	)

	loc = Location(latitude, longitude, tz=tz)

	# clearsky irradiance estimate (ineichen model)
	cs = loc.get_clearsky(times, model='ineichen')

	# calculate plane-of-array total irradiance
	solpos = loc.get_solarposition(times)
	airmass = pvlib.atmosphere.get_relative_airmass(solpos['zenith'])
	# extra-terrestrial radiation required by some POA models (e.g. 'haydavies')
	dni_extra = pvlib.irradiance.get_extra_radiation(times)
	poa = pvlib.irradiance.get_total_irradiance(
		surface_tilt,
		surface_azimuth,
		solpos['zenith'],
		solpos['azimuth'],
		cs['dni'],
		cs['ghi'],
		cs['dhi'],
		dni_extra=dni_extra,
		model='haydavies',
	)

	poa_global = poa['poa_global']

	# ---------- cloud perturbation (quick stochastic model) ----------
	# create a smooth random multiplicative cloud factor to perturb POA
	# this simulates passing clouds and short-term variability
	try:
		freq_delta = pd.to_timedelta(freq)
	except Exception:
		freq_delta = pd.Timedelta('5min')
	# smoothing window ~30 minutes
	window = max(1, int(pd.Timedelta('30min') / freq_delta))
	rng = np.random.default_rng(20251104)
	noise = rng.normal(loc=0.0, scale=0.35, size=len(poa_global))
	noise_s = pd.Series(noise, index=poa_global.index)
	smooth = noise_s.rolling(window=window, center=True, min_periods=1).mean()
	# convert to multiplicative factor between 0.2 and 1.0
	cloud_factor = (1.0 - 0.6 * (smooth - smooth.min()) / (smooth.max() - smooth.min() + 1e-9)).clip(0.2, 1.0)
	perturbed_poa = poa_global * cloud_factor
	# use perturbed POA for power calculation
	poa_used = perturbed_poa

	# simplified DC power model (linear with irradiance)
	p_dc_kw = capacity_kw * (poa_used / 1000.0) * derate
	inverter_eff = 0.96
	p_ac_kw = p_dc_kw * inverter_eff

	# try to read a module V_mp from the CEC database; fallback to default
	try:
		cec = pvlib.pvsystem.retrieve_sam('CECMod')
		first_mod = cec.iloc[0]
		for key in ('V_mp', 'Vmp', 'V_mp_ref', 'Vmpo'):
			if key in first_mod.index:
				v_mp_module = float(first_mod[key])
				break
		else:
			v_mp_module = v_mp_module_default
	except Exception:
		v_mp_module = v_mp_module_default

	# modules in series to approximate target system voltage
	modules_in_series = max(1, int(round(target_system_voltage / v_mp_module)))
	v_array = v_mp_module * modules_in_series

	# array current I = P / V (P in W)
	i_array = (p_dc_kw * 1000.0) / v_array
	i_array = np.where(p_dc_kw <= 0, 0.0, i_array)

	load_array_kw = np.full_like(p_ac_kw, fill_value=load_kw)
	grid_power_kw = load_array_kw - p_ac_kw  # Positive when drawing from grid, negative when exporting to grid

	df = pd.DataFrame(
		{
			'poa_global': poa_global.values,
			'p_dc_kw': p_dc_kw.values,
			'p_ac_kw': p_ac_kw.values,
			'v_array': np.full(len(times), v_array),
			'i_array': i_array,
			'load_kw': load_array_kw,
			'grid_power_kw': grid_power_kw.values,
		},
		index=times,
	)

	df.attrs.update(
		{
			'v_mp_module': v_mp_module,
			'modules_in_series': modules_in_series,
			'v_array_nominal': v_array,
			'location': {'lat': latitude, 'lon': longitude, 'tz': tz},
			'capacity_kw': capacity_kw,
			'load_kw': load_kw,
		}
	)

	return df


def plot_results(df, show=True, savepath=None):
	plt.figure(figsize=(12, 9))

	ax1 = plt.subplot(311)
	ax1.plot(df.index, df['p_ac_kw'], label='PV AC (kW)')
	ax1.plot(df.index, df['load_kw'], label='Load (kW)', linestyle='--')
	ax1.plot(df.index, df['grid_power_kw'], label='Grid Power (kW)')
	ax1.set_ylabel('Power (kW)')
	ax1.legend()
	ax1.grid(True)

	# grid drawing mask: times when drawing power from the grid (positive grid power)
	grid_drawing_mask = df['grid_power_kw'] > 0
	# timestep in hours (assumes uniform spacing)
	if len(df.index) > 1:
		timestep_hours = (df.index[1] - df.index[0]).total_seconds() / 3600.0
	else:
		timestep_hours = 0

	total_grid_drawing_intervals = int(grid_drawing_mask.sum())
	total_grid_drawing_hours = total_grid_drawing_intervals * timestep_hours
	total_grid_drawing_kwh = df.loc[grid_drawing_mask, 'grid_power_kw'].sum() * timestep_hours
	max_grid_drawing_kw = df['grid_power_kw'].max()

	# longest continuous grid drawing period
	groups = (grid_drawing_mask != grid_drawing_mask.shift(1)).cumsum()
	continuous = (
		df.groupby(groups)
		.apply(lambda g: (g.index[-1] - g.index[0]).total_seconds() / 3600.0
			   if g['grid_power_kw'].iloc[0] > 0 else 0)
	)
	longest_continuous_hours = continuous.max() if not continuous.empty else 0

	print('Grid power statistics:')
	print(f'  Total grid drawing intervals: {total_grid_drawing_intervals}')
	print(f'  Total grid drawing hours: {total_grid_drawing_hours:.2f} h')
	print(f'  Total grid energy drawn: {total_grid_drawing_kwh:.2f} kWh')
	print(f'  Max grid power at any time: {max_grid_drawing_kw:.2f} kW')
	print(f'  Longest continuous grid drawing: {longest_continuous_hours:.2f} h')

	# Shade grid drawing regions on the power subplot
	ylim = ax1.get_ylim()
	ax1.fill_between(df.index, ylim[0], ylim[1], where=grid_drawing_mask,
					 color='red', alpha=0.12, transform=ax1.get_xaxis_transform())
	ax1.text(0.01, 0.95, 'Shaded = Drawing from grid', transform=ax1.transAxes,
			 verticalalignment='top')

	ax2 = plt.subplot(312, sharex=ax1)
	ax2.plot(df.index, df['v_array'], color='C3')
	ax2.set_ylabel('PV Voltage (V)')
	ax2.grid(True)

	ax3 = plt.subplot(313, sharex=ax1)
	ax3.plot(df.index, df['i_array'], color='C4')
	ax3.set_ylabel('PV Current (A)')
	ax3.set_xlabel('Time')
	ax3.grid(True)

	plt.tight_layout()
	if savepath:
		plt.savefig(savepath, dpi=150)
	if show:
		plt.show()


if __name__ == '__main__':
    df = simulate_pv_day(
        latitude=-37.8136,  # Melbourne
        longitude=144.9631,
        tz='Australia/Melbourne',
        date='2025-11-04',
        capacity_kw=2.0,
        load_kw=1.0,
        derate=0.85,
        surface_tilt=25,
        surface_azimuth=180,
        target_system_voltage=360,
        freq='1min',  # 改为1分钟
    )
    from scipy.signal import savgol_filter
    window_length = 61  
    df['p_ac_kw'] = pd.Series(
        savgol_filter(df['p_ac_kw'], window_length, 3),
        index=df.index
    )
    
    # 重新计算net power
    df['net_kw'] = df['p_ac_kw'] - df['load_kw']

    print('Simulation complete, sample data:\n', df.head())
    plot_results(df, show=True, savepath='pv_day_plot_smooth.png')
