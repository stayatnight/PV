import requests
from datetime import datetime

lat = -33.8688
lon = 151.2093
date = '2025-11-04'

def try_url(name, url, timeout=10):
    print('\n---', name, '---')
    print('URL:', url)
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        print('Status:', r.status_code)
        # print small sample
        txt = r.text[:1000]
        print('Sample response (first 1000 chars):')
        print(txt)
    except Exception as e:
        print('Request failed:', type(e).__name__, e)

# PVGIS hourly (may be blocked)
pvgis_url = f"https://re.jrc.ec.europa.eu/api/tmy?lat={lat}&lon={lon}&outputformat=json"
try_url('PVGIS TMY', pvgis_url)

# Open-Meteo
open_url = (
    'https://api.open-meteo.com/v1/forecast'
    f'?latitude={lat}&longitude={lon}&hourly=shortwave_radiation,direct_radiation,temperature_2m,windspeed_10m'
    f'&start_date={date}&end_date={date}&timezone=Australia%2FSydney'
)
try_url('Open-Meteo', open_url)

# NASA POWER (no API key)
# Example: https://power.larc.nasa.gov/api/temporal/hourly/point?parameters=ALLSKY_SFC_SW_DWN&community=RE&start=20251104&end=20251104&latitude=-33.8688&longitude=151.2093&format=JSON
start = datetime.strptime(date, '%Y-%m-%d').strftime('%Y%m%d')
end = start
nasa_url = (
    'https://power.larc.nasa.gov/api/temporal/hourly/point'
    f'?parameters=ALLSKY_SFC_SW_DWN,ALLSKY_SFC_LW_DWN&community=RE&start={start}&end={end}'
    f'&latitude={lat}&longitude={lon}&format=JSON'
)
try_url('NASA POWER', nasa_url)

print('\nDone tests.')
