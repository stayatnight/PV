import sys
import datetime
import requests

lat = -33.8688
lon = 151.2093
date = '2025-11-04'
start = f"{date}T00:00"
end = f"{date}T23:00"
url = (
    'https://api.open-meteo.com/v1/forecast'
    f'?latitude={lat}&longitude={lon}&hourly=shortwave_radiation,direct_radiation,temperature_2m,windspeed_10m'
    f'&start_date={date}&end_date={date}&timezone=Australia%2FSydney'
)
print('Requesting', url)
try:
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    data = r.json()
    hourly = data.get('hourly', {})
    times = hourly.get('time', [])
    sw = hourly.get('shortwave_radiation', [])
    dr = hourly.get('direct_radiation', [])
    temp = hourly.get('temperature_2m', [])
    wind = hourly.get('windspeed_10m', [])
    print('Got', len(times), 'hourly points')
    for i in range(min(6, len(times))):
        print(times[i], 'SW:', sw[i], 'DR:', dr[i], 'T:', temp[i], 'W:', wind[i])
except Exception as e:
    print('Request failed:', type(e).__name__, e)
    sys.exit(1)
