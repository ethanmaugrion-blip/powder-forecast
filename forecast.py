"""Nightly powder forecast for six Colorado ski areas (model v6.2: HRRR + GFS + NBM).

python forecast.py            -> forecast for tomorrow morning, saved to docs/data/live.json
python forecast.py --measure  -> fill in what actually fell for past nights (SNOTEL)
"""
import json, os, sys, warnings, datetime as dt
import numpy as np, pandas as pd, joblib
warnings.filterwarnings('ignore')

DRIVE_FOLDER = '15d_Nvwx7-2hEiJOZpdrrmjyQi45IJOKY'   # "7 Website files (shared)" in Google Drive
MODELS, LIVE, REPLAY = 'models/', 'docs/data/live.json', 'docs/data/replay.json'
AREA_NAMES = {'A-Basin': 'Arapahoe Basin', 'Breckenridge': 'Breckenridge', 'Copper': 'Copper',
              'Eldora': 'Eldora', 'Loveland': 'Loveland', 'Winter Park': 'Winter Park'}


def get_models():
    need = ['model_a_v6_2.joblib', 'model_settings_v6_2.json', 'model_a_v4.joblib', 'model_settings_v4.json',
            'chance_3in_model_conf.joblib', 'chance_3in_fix_conf.joblib', 'chance_settings_conf.json',
            'snotel_stations_near_mountains.csv', 'replay.json']
    if not all(os.path.exists(MODELS + f) for f in need):
        import gdown, glob, shutil
        os.makedirs(MODELS, exist_ok=True)
        got = gdown.download_folder(id=DRIVE_FOLDER, output=MODELS, quiet=False, remaining_ok=True)
        print('downloaded:', got)
        for f in need:   # gdown may put files in a subfolder named after the Drive folder
            hits = [p for p in glob.glob(MODELS + '**/' + f, recursive=True) if os.path.isfile(p)]
            if hits and not os.path.exists(MODELS + f):
                shutil.move(hits[0], MODELS + f)
    missing = [f for f in need if not os.path.exists(MODELS + f)]
    if missing:
        raise SystemExit(f'model files missing after download: {missing}')
    os.makedirs('docs/data', exist_ok=True)
    with open(MODELS + 'replay.json') as a, open(REPLAY, 'w') as b:
        b.write(a.read())


def load_live():
    try:
        return json.load(open(LIVE))
    except Exception:
        return {'nights': []}


def save_live(live):
    live['updated_utc'] = dt.datetime.utcnow().strftime('%Y-%m-%d %H:%M')
    live['nights'] = sorted(live['nights'], key=lambda n: n['date'])[-400:]
    json.dump(live, open(LIVE, 'w'), indent=1)


# ---------------------------------------------------------------- forecast
def point_values(ds, var, stations):
    lat, lon = ds['latitude'], ds['longitude']
    out = []
    for _, s in stations.iterrows():
        slon = s['lon'] % 360 if float(lon.max()) > 180 else s['lon']
        if lat.ndim == 1:
            out.append(float(ds[var].sel(latitude=s['lat'], longitude=slon, method='nearest')))
        else:
            d = ((lat - s['lat'])**2 + (lon - slon)**2).values
            spot = np.unravel_index(int(np.argmin(d)), d.shape)
            out.append(float(ds[var].values[spot]))
    return np.array(out)


def first_var(ds):
    if isinstance(ds, list):
        ds = ds[0]
    return ds, list(ds.data_vars)[0]


def add_features(df):
    T = df['t700_c'] + 273.15
    df['qs_gkg'] = 0.622 * 611 * np.exp(6141 * (1 / 273.15 - 1 / T)) / 70000 * 1000
    df['q_gkg'] = df['qs_gkg'] * df['rh700'] / 100
    df['wind_ms'] = np.sqrt(df['u700']**2 + df['v700']**2)
    wf = (np.degrees(np.arctan2(-df['u700'], -df['v700'])) + 360) % 360
    df['dir_sin'], df['dir_cos'] = np.sin(np.radians(wf)), np.cos(np.radians(wf))
    df['moisture_flux'] = df['wind_ms'] * df['q_gkg']
    runs = df[['hrrr_in', 'hrrr12_in', 'hrrr06_in']]
    df['hrrr_mean3'] = runs.mean(axis=1)
    df['hrrr_spread'] = runs.max(axis=1) - runs.min(axis=1)
    df['hrrr_trend'] = df['hrrr_in'] - df['hrrr06_in']
    df['hrrr_minus_gfs'] = df['hrrr_in'] - df['gfs_in']
    df['blend2_mean'] = df[['hrrr_in', 'gfs_in']].mean(axis=1)
    df['blend2_spread'] = (df['hrrr_in'] - df['gfs_in']).abs()
    if 'nbm_in' in df:
        df['nbm_in'] = df['nbm_in'].clip(lower=0)
        df['hrrr_minus_nbm'] = df['hrrr_in'] - df['nbm_in']
        m3 = df[['hrrr_in', 'gfs_in', 'nbm_in']]
        df['blend3_mean'] = m3.mean(axis=1)
        df['blend3_spread'] = m3.max(axis=1) - m3.min(axis=1)
        df['nbm_snow_in'] = df['nbm_snow_in'].clip(lower=0)
        df['nbm_ratio'] = np.where(df['nbm_in'] >= 0.02, df['nbm_snow_in'] / df['nbm_in'].clip(lower=0.02), np.nan)
    return df


def forecast(morning=None):
    import xarray as xr
    from herbie import Herbie
    stations = pd.read_csv(MODELS + 'snotel_stations_near_mountains.csv')
    now = pd.Timestamp.utcnow().tz_localize(None)
    morning = pd.Timestamp(morning) if morning else (now - pd.Timedelta(hours=7)).normalize() + pd.Timedelta(days=1)
    day = morning - pd.Timedelta(days=1)
    run18, run12 = day + pd.Timedelta(hours=18), day + pd.Timedelta(hours=12)
    pv = lambda ds, v: point_values(ds, v, stations)

    def hrrr_water(run, start):
        p1, v1 = first_var(Herbie(run, model='hrrr', product='sfc', fxx=start, verbose=False).xarray(f':APCP:surface:0-{start} hour acc'))
        p2, v2 = first_var(Herbie(run, model='hrrr', product='sfc', fxx=start + 16, verbose=False).xarray(f':APCP:surface:0-{start + 16} hour acc'))
        return (pv(p2, v2) - pv(p1, v1)) / 25.4

    fc = stations[['triplet', 'name', 'nearest_mountain', 'lat', 'lon', 'elev_ft']].copy()
    up = Herbie(run18, model='hrrr', product='prs', fxx=14, verbose=False).xarray(':(?:TMP|RH|UGRD|VGRD):700 mb:')
    if isinstance(up, list):
        up = xr.merge(up, compat='override')
    fc['hrrr_in'] = hrrr_water(run18, 6)
    fc['hrrr12_in'] = hrrr_water(run18 - pd.Timedelta(hours=6), 12)
    fc['hrrr06_in'] = hrrr_water(run18 - pd.Timedelta(hours=12), 18)
    fc['t700_c'] = pv(up, 't') - 273.15
    fc['rh700'], fc['u700'], fc['v700'] = pv(up, 'r'), pv(up, 'u'), pv(up, 'v')
    try:
        g = lambda f: pv(*first_var(Herbie(run12, model='gfs', product='pgrb2.0p25', fxx=f, verbose=False).xarray(f':APCP:surface:0-{f} hour acc'))) / 25.4
        fc['gfs_in'] = (g(28) - g(12)).clip(0)
    except Exception as e:
        print('GFS not available:', str(e)[:120])
        fc['gfs_in'] = np.nan
    model_name = 'v6_2'
    try:
        nf = lambda f, s: pv(*first_var(Herbie(run12, model='nbm', product='co', fxx=f, verbose=False).xarray(s)))
        water, snow, pop = 0, 0, []
        for f in (18, 24, 30):
            water = water + nf(f, f':APCP:surface:{f - 6}-{f} hour acc fcst:nan') / 25.4
            snow = snow + nf(f, f':ASNOW:surface:{f - 6}-{f} hour acc fcst:nan') * 39.37
            pop.append(nf(f, f':APCP:surface:{f - 6}-{f} hour acc fcst:prob >0.254'))
        fc['nbm_in'], fc['nbm_snow_in'], fc['nbm_pop'] = water, snow, np.max(pop, axis=0)
        fc['nbm_t2m_c'] = nf(24, ':TMP:2 m above ground:24 hour fcst:nan') - 273.15
        if fc['nbm_in'].max() > 5 or fc['nbm_snow_in'].max() > 60 or fc['nbm_pop'].max() > 100.5:
            raise ValueError('implausible NBM values')
    except Exception as e:
        print('NBM not available, using v4:', str(e)[:120])
        model_name = 'v4'
    model = joblib.load(MODELS + f'model_a_{model_name}.joblib')
    settings = json.load(open(MODELS + f'model_settings_{model_name}.json'))
    ch_model = joblib.load(MODELS + 'chance_3in_model_conf.joblib')
    ch_fix = joblib.load(MODELS + 'chance_3in_fix_conf.joblib')
    ch_set = json.load(open(MODELS + 'chance_settings_conf.json'))

    fc['month'] = morning.month
    fc = add_features(fc)
    fc['water_in'] = model.predict(fc[settings['features']]).clip(0)
    fc['slr'] = np.where(fc['t700_c'] > settings['slr_switch_t700_c'], settings['slr_warm'], settings['slr_cold'])
    fc['snow_in'] = fc['water_in'] * fc['slr']
    fc['p3'] = ch_model.predict_proba(fc[ch_set['features']])[:, 1]
    six = ch_set.get('lookup_6in_var', 'hrrr_mean3')
    areas = []
    for a, x in fc.groupby('nearest_mountain'):
        band = int(np.digitize([x[six].mean()], ch_set['bands_6in'])[0])
        areas.append({'area': AREA_NAMES.get(a, a), 'key': a,
                      'fc': round(float(x['snow_in'].mean()), 1),
                      'chance3': int(round(float(ch_fix.predict([x['p3'].mean()])[0]) * 100)),
                      'chance6': int(round(float(ch_set['lookup_6in'].get(str(band), 0)) * 100)),
                      'slr': float(x['slr'].mean()), 'measured': None, 'temp8': None})
    areas.sort(key=lambda r: -r['fc'])
    live = load_live()
    live['nights'] = [n for n in live['nights'] if n['date'] != morning.strftime('%Y-%m-%d')]
    live['nights'].append({'date': morning.strftime('%Y-%m-%d'), 'model': model_name,
                           'made_utc': now.strftime('%Y-%m-%d %H:%M'), 'areas': areas})
    save_live(live)
    print(f'forecast for {morning.date()} with {model_name}:', ', '.join(f"{r['area']} {r['fc']} in." for r in areas))


# ---------------------------------------------------------------- what fell
def measure():
    stations = pd.read_csv(MODELS + 'snotel_stations_near_mountains.csv')
    live = load_live()
    today = (pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(hours=7)).normalize()
    changed = False
    for n in live['nights']:
        day = pd.Timestamp(n['date'])
        if day > today or all(a['measured'] is not None for a in n['areas']) or (today - day).days > 7:
            continue
        got = {}
        for _, s in stations.iterrows():
            url = ('https://wcc.sc.egov.usda.gov/reportGenerator/view_csv/customSingleStationReport/hourly/'
                   f"{s['triplet']}/{(day - pd.Timedelta(days=1)).date()},{day.date()}/WTEQ::value,PREC::value,TOBS::value")
            try:
                h = pd.read_csv(url, comment='#')
                h.columns = ['time', 'swe', 'prec', 'tobs']
                h['time'] = pd.to_datetime(h['time'])
                h['swe'] = h['swe'].rolling(3, center=True, min_periods=1).median()
                h = h.drop_duplicates('time').set_index('time')
                a, b = h.loc[day - pd.Timedelta(hours=8)], h.loc[day + pd.Timedelta(hours=8)]
                pillow, gauge = max(b['swe'] - a['swe'], 0), max(b['prec'] - a['prec'], 0)
                water = gauge if (pillow >= 0.3 and gauge < 0.1) else pillow   # drift night: trust the gauge
                got.setdefault(s['nearest_mountain'], []).append((water, b['tobs']))
            except Exception:
                pass
        for a in n['areas']:
            vals = got.get(a['key'])
            if vals and a['measured'] is None:
                a['measured'] = round(float(np.mean([v[0] for v in vals])) * a['slr'], 1)
                t = [v[1] for v in vals if pd.notna(v[1])]
                a['temp8'] = int(round(float(np.mean(t)))) if t else None
                changed = True
    if changed:
        save_live(live)
    print('measured updated' if changed else 'nothing new to measure')


if __name__ == '__main__':
    get_models()
    if '--measure' in sys.argv:
        measure()
    else:
        forecast(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else None)
