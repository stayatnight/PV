from draw import simulate_pv_day

# Use same parameters as draw.py
DF = simulate_pv_day(
    latitude=-33.8688,
    longitude=151.2093,
    tz='Australia/Sydney',
    date='2025-11-04',
    capacity_kw=2.0,
    load_kw=1.0,
    derate=0.85,
    surface_tilt=25,
    surface_azimuth=180,
    target_system_voltage=360,
    freq='15min',
)

mask = DF['p_ac_kw'] >= DF['load_kw']

intervals = []
prev_ts = None
in_interval = False
start = None
for ts, val in mask.items():
    if val and not in_interval:
        start = ts
        in_interval = True
    elif not val and in_interval:
        end = prev_ts
        intervals.append((start, end))
        in_interval = False
    prev_ts = ts

# handle trailing interval
if in_interval:
    intervals.append((start, prev_ts))

print('Meeting intervals (PV >= load):')
if not intervals:
    print('  None')
else:
    for s, e in intervals:
        duration_h = (e - s).total_seconds() / 3600.0 + (DF.index[1] - DF.index[0]).total_seconds() / 3600.0
        print(f'  {s}  ->  {e}   duration {duration_h:.2f} h')

# Also print the earliest start and latest end where PV meets load
if intervals:
    earliest = intervals[0][0]
    latest = intervals[-1][1]
    print('\nEarliest meeting start:', earliest)
    print('Latest meeting end:', latest)
    print('Approximate continuous span from earliest to latest (may include gaps):', latest - earliest)
