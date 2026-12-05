# %%
from pathlib import Path
from datetime import datetime, timezone
from io import BytesIO
from zipfile import ZipFile
import json
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import sklearn
from IPython.display import display
from sklearn.model_selection import GroupShuffleSplit
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path.cwd()
CACHE = ROOT.parent / 'outputs' / 'sources'
if not CACHE.is_dir():
    CACHE = ROOT / 'source_data'
RUN = ROOT / 'results' / datetime.now(timezone.utc).strftime('analysis_%Y%m%d_%H%M%S_%f')
RUN.mkdir(parents=True, exist_ok=False)
SEED = 42
plt.rcParams.update({'font.size': 10, 'figure.dpi': 110})
print('Python:', sys.executable)
print('Output folder:', RUN)
print('GeoPandas:', gpd.__version__, '| scikit-learn:', sklearn.__version__)
(RUN / 'environment.json').write_text(json.dumps({'python_executable': sys.executable, 'python_version': sys.version, 'geopandas': gpd.__version__, 'sklearn': sklearn.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}, indent=2))

# %%
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import zipfile
from uuid import uuid4
import requests

CACHE.mkdir(parents=True, exist_ok=True)
ACS = 'https://www2.census.gov/programs-surveys/acs/summary_file/2024/table-based-SF/'
SOURCES = {
    'septa_gtfs_v202503161.zip': 'https://github.com/septadev/GTFS/releases/download/v202503161/gtfs_public.zip',
    'tl_2024_42_tract.zip': 'https://www2.census.gov/geo/tiger/TIGER2024/TRACT/tl_2024_42_tract.zip',
    'acsdt5y2024-b01003.dat': ACS + 'data/5YRData/acsdt5y2024-b01003.dat',
    'acsdt5y2024-b19013.dat': ACS + 'data/5YRData/acsdt5y2024-b19013.dat',
    'acsdt5y2024-b08201.dat': ACS + 'data/5YRData/acsdt5y2024-b08201.dat',
    'ACS20245YR_Table_Shells.txt': ACS + 'documentation/ACS20245YR_Table_Shells.txt',
    'septa_release.json': 'https://api.github.com/repos/septadev/GTFS/releases/tags/v202503161',
    'septa_gis_item.json': 'https://www.arcgis.com/sharing/rest/content/items/b227f3ddbe3e47b4bcc7b7c65ef2cef6?f=json',
}

def fetch(item):
    name, url = item
    path = CACHE / name
    if path.exists():
        print('Using existing snapshot:', name, flush=True)
    else:
        with requests.get(url, stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            temporary = path.with_suffix(path.suffix + '.' + uuid4().hex + '.part')
            with temporary.open('xb') as handle:
                for block in response.iter_content(1024 * 1024):
                    handle.write(block)
            temporary.rename(path)
        print('Downloaded:', name, path.stat().st_size, flush=True)
    if path.suffix == '.zip':
        with zipfile.ZipFile(path) as archive:
            assert archive.testzip() is None
    elif path.suffix == '.dat':
        with path.open() as handle:
            assert handle.readline().startswith('GEO_ID|')
    return {
        'file': name, 'url': url, 'bytes': path.stat().st_size,
        'sha256': hashlib.file_digest(path.open('rb'), 'sha256').hexdigest(),
        'snapshot_recorded_utc': datetime.now(timezone.utc).isoformat(),
    }

def verify_manifest(current, saved):
    old = {item['file']: item for item in saved}
    new = {item['file']: item for item in current}
    if set(old) != set(new):
        raise ValueError('Source manifest file list mismatch; preserve and inspect both snapshots.')
    for name in old:
        for field in ['bytes', 'sha256', 'url']:
            if old[name][field] != new[name][field]:
                raise ValueError(f'Source mismatch for {name}: {field}; original manifest preserved.')


if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=4) as pool:
        manifest = list(pool.map(fetch, SOURCES.items()))
    manifest_path = CACHE / 'download_manifest.json'
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps(manifest, indent=2))
    else:
        verify_manifest(manifest, json.loads(manifest_path.read_text()))
    print('Verified source files:', len(manifest))

# %%
import pandas as pd
import geopandas as gpd


def boarding_stop_ids(records):
    return set(records.loc[records.pickup_type.fillna('0') != '1', 'stop_id'])


def active_services(calendar, exceptions, dates):
    active = set()
    for day in pd.to_datetime(dates):
        key = day.strftime('%Y%m%d')
        weekday = day.strftime('%A').lower()
        selected = calendar.loc[
            (calendar['start_date'] <= key) & (calendar['end_date'] >= key)
            & (calendar[weekday].astype(int) == 1), 'service_id'
        ]
        daily = set(selected)
        changes = exceptions.loc[exceptions['date'] == key]
        daily -= set(changes.loc[changes['exception_type'] == '2', 'service_id'])
        daily |= set(changes.loc[changes['exception_type'] == '1', 'service_id'])
        active |= daily
    return active


def clean_estimates(values):
    numeric = pd.to_numeric(values, errors='coerce')
    return numeric.where(numeric >= 0)


def assign_stops(stops, tracts):
    unique = stops.drop_duplicates('stop_id').copy()
    joined = gpd.sjoin(unique, tracts[['GEOID', 'geometry']], how='left', predicate='intersects')
    candidates = joined.loc[joined['GEOID'].notna()].copy()
    boundary = candidates.loc[candidates.duplicated('stop_id', keep=False)].copy()
    assigned = candidates.sort_values(['stop_id', 'GEOID']).drop_duplicates('stop_id')
    outside = joined.loc[joined['GEOID'].isna()].copy()
    assert assigned['stop_id'].is_unique
    assert len(assigned) + len(outside) == len(unique)
    return assigned.drop(columns='index_right'), outside.drop(columns='index_right'), boundary

# %%
with ZipFile(CACHE / 'septa_gtfs_v202503161.zip') as outer:
    bus_zip = ZipFile(BytesIO(outer.read('google_bus.zip')))

def read_gtfs(name):
    return pd.read_csv(bus_zip.open(name), dtype=str, keep_default_na=False)

routes = read_gtfs('routes.txt')
trips = read_gtfs('trips.txt')
stops = read_gtfs('stops.txt')
calendar = read_gtfs('calendar.txt')
exceptions = read_gtfs('calendar_dates.txt')
feed_info = read_gtfs('feed_info.txt')
week = pd.date_range('2025-03-24', '2025-03-30')
services = active_services(calendar, exceptions, week)
bus_routes = routes.loc[routes.route_type.isin(['3', '11'])].copy()
selected_trips = trips.loc[trips.route_id.isin(bus_routes.route_id) & trips.service_id.isin(services)]
trip_ids = set(selected_trips.trip_id)
stop_ids = set()
route_stop_rows = 0
for chunk in pd.read_csv(bus_zip.open('stop_times.txt'), dtype=str,
                         usecols=['trip_id', 'stop_id', 'pickup_type'], chunksize=250000):
    selected = chunk.loc[chunk.trip_id.isin(trip_ids)]
    route_stop_rows += len(selected)
    stop_ids.update(boarding_stop_ids(selected))
bus_zip.close()

assert stops.stop_id.is_unique
bus_stops = stops.loc[stops.stop_id.isin(stop_ids) & stops.location_type.isin(['', '0'])].copy()
for col in ['stop_lon', 'stop_lat']:
    bus_stops[col] = pd.to_numeric(bus_stops[col], errors='raise')
assert bus_stops.stop_lon.between(-180, 180).all()
assert bus_stops.stop_lat.between(-90, 90).all()
points = gpd.GeoDataFrame(bus_stops, geometry=gpd.points_from_xy(bus_stops.stop_lon, bus_stops.stop_lat), crs=4326)
display(feed_info)
display(bus_routes.groupby('route_type').size().rename('route_count').to_frame())
print('Active bus trips:', len(selected_trips))
print('Repeated trip-stop records:', route_stop_rows)
print('Unique regional boarding stops:', len(points))
bus_routes.to_csv(RUN / 'included_bus_routes.csv', index=False)

# %%
tracts = gpd.read_file(CACHE / 'tl_2024_42_tract.zip')
tracts = tracts.loc[tracts.COUNTYFP == '101'].copy().to_crs(4326)
assert tracts.GEOID.is_unique and tracts.geometry.is_valid.all()
assigned, outside, boundary = assign_stops(points, tracts)
counts = assigned.groupby('GEOID').size()
tracts['bus_stop_count'] = tracts.GEOID.map(counts).fillna(0).astype(int)
tracts['land_km2'] = pd.to_numeric(tracts.ALAND) / 1_000_000
tracts['stop_density'] = tracts.bus_stop_count / tracts.land_km2.replace(0, np.nan)
assert tracts.bus_stop_count.sum() == len(assigned)
assert assigned.stop_id.is_unique
city = tracts.to_crs(26918).geometry.union_all()
outside_projected = outside.to_crs(26918)
near_outside = outside_projected.loc[outside_projected.distance(city) <= 100].copy()
near_outside['distance_to_city_m'] = near_outside.distance(city)
assigned.drop(columns='geometry').to_csv(RUN / 'philadelphia_bus_stops.csv', index=False)
boundary.drop(columns='geometry').to_csv(RUN / 'boundary_stop_candidates.csv', index=False)
near_outside.drop(columns='geometry').to_csv(RUN / 'outside_stops_within_100m.csv', index=False)
print('Census tracts:', len(tracts))
print('Unique Philadelphia bus boarding stops:', len(assigned))
print('Tracts with zero stops:', int((tracts.bus_stop_count == 0).sum()))
print('Boundary stops with multiple tract candidates:', boundary.stop_id.nunique())
print('Outside stops within 100 m of the city:', len(near_outside))
print('Same-coordinate boarding stop IDs retained:', int(assigned.duplicated(['stop_lon', 'stop_lat']).sum()))

# %%
acs_tables = []
for table, columns in {
    'b01003': ['B01003_E001', 'B01003_M001'],
    'b19013': ['B19013_E001', 'B19013_M001'],
    'b08201': ['B08201_E001', 'B08201_M001', 'B08201_E002', 'B08201_M002'],
}.items():
    pieces = []
    for chunk in pd.read_csv(CACHE / f'acsdt5y2024-{table}.dat', sep='|', dtype=str,
                             usecols=['GEO_ID'] + columns, chunksize=50000):
        pieces.append(chunk.loc[chunk.GEO_ID.str.startswith('1400000US42101')])
    frame = pd.concat(pieces, ignore_index=True)
    frame['GEOID'] = frame.GEO_ID.str.removeprefix('1400000US')
    assert frame.GEOID.is_unique and set(frame.GEOID) == set(tracts.GEOID)
    for col in columns:
        frame[col + '_raw'] = frame[col]
        frame[col] = clean_estimates(frame[col])
    acs_tables.append(frame.drop(columns='GEO_ID'))

table = tracts.copy()
for frame in acs_tables:
    table = table.merge(frame, on='GEOID', how='left', validate='one_to_one')
table['income'] = table.B19013_E001
table['population'] = table.B01003_E001
table['households'] = table.B08201_E001
table['zero_vehicle_share'] = table.B08201_E002 / table.households.where(table.households > 0)
table['population_density'] = table.population / table.land_km2.where(table.land_km2 > 0)
reasons = pd.DataFrame({
    'income_missing_or_nonpositive': table.income.isna() | (table.income <= 0),
    'population_missing_or_nonpositive': table.population.isna() | (table.population <= 0),
    'households_missing_or_nonpositive': table.households.isna() | (table.households <= 0),
    'land_missing_or_nonpositive': table.land_km2.isna() | (table.land_km2 <= 0),
    'vehicle_share_unavailable': table.zero_vehicle_share.isna(),
}, index=table.index)
table['model_eligible'] = ~reasons.any(axis=1)
table['exclusion_reason'] = reasons.apply(lambda row: '; '.join(row.index[row]), axis=1)
assert table.loc[table.model_eligible, 'zero_vehicle_share'].between(0, 1).all()
model_data = table.loc[table.model_eligible].copy().sort_values('GEOID').reset_index(drop=True)
table.drop(columns='geometry').to_csv(RUN / 'tract_analysis_all.csv', index=False)
table.loc[~table.model_eligible].drop(columns='geometry').to_csv(RUN / 'excluded_tracts.csv', index=False)
table.to_file(RUN / 'tract_analysis.geojson', driver='GeoJSON')
shells = pd.read_csv(CACHE / 'ACS20245YR_Table_Shells.txt', sep='|', dtype=str)
shells.loc[shells['Unique ID'].isin(['B01003_001', 'B19013_001', 'B08201_001', 'B08201_002'])].to_csv(RUN / 'variable_definitions.csv', index=False)
print('Tracts available for the same-sample model comparison:', len(model_data))
print('Tracts excluded:', len(table) - len(model_data))
display(reasons.sum().rename('tract_count').to_frame())
display(model_data[['income', 'population_density', 'zero_vehicle_share', 'stop_density']].describe().round(2))

# %%
mapped = table.to_crs(26918)
fig, axes = plt.subplots(1, 2, figsize=(11, 7))
for ax, col, title, palette in [
    (axes[0], 'income', 'Median household income (2024 dollars)', 'YlGnBu'),
    (axes[1], 'stop_density', 'Bus boarding stops per land km²', 'YlOrRd'),
]:
    mapped.plot(column=col, ax=ax, cmap=palette, linewidth=0.15, edgecolor='white',
                legend=True, legend_kwds={'shrink': 0.6},
                missing_kwds={'color': '#d9d9d9', 'label': 'Unavailable'})
    ax.set_title(title, fontsize=11)
    ax.set_axis_off()
fig.suptitle('Philadelphia | Spring 2025 bus stops and ACS 2020–2024', fontsize=13)
fig.text(0.5, 0.04, 'Gray: unavailable income. Stops are boarding locations, not service frequency.', ha='center', fontsize=9)
fig.savefig(RUN / 'income_and_bus_stop_density.png', dpi=180, bbox_inches='tight')
plt.show()

model_data['income_group'] = pd.qcut(model_data.income, 4, labels=['Lowest income', 'Lower middle', 'Upper middle', 'Highest income'])
income_summary = model_data.groupby('income_group', observed=True).agg(
    tracts=('GEOID', 'size'), median_income=('income', 'median'),
    median_stop_density=('stop_density', 'median'), median_population_density=('population_density', 'median'),
    median_zero_vehicle_share=('zero_vehicle_share', 'median'))
income_summary.to_csv(RUN / 'income_group_summary.csv')
display(income_summary.round(2))
fig, ax = plt.subplots(figsize=(8, 4.5))
groups = list(income_summary.index)
ax.boxplot([model_data.loc[model_data.income_group == g, 'stop_density'] for g in groups], tick_labels=groups)
ax.set(ylabel='Bus stops per land km²', title='Stop density by income quartile (unadjusted)')
fig.tight_layout()
fig.savefig(RUN / 'income_group_comparison.png', dpi=180)
plt.show()

# %%
centers = model_data.to_crs(26918).centroid
gx = np.floor(centers.x / 3000).astype(int)
gy = np.floor(centers.y / 3000).astype(int)
model_data['spatial_group'] = gx.astype(str) + '_' + gy.astype(str)
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
development_index, test_index = next(splitter.split(model_data, groups=model_data.spatial_group))
development = model_data.iloc[development_index]
train_local, val_local = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(
    development, groups=development.spatial_group))
model_data['split'] = 'test'
model_data.loc[development.index[train_local], 'split'] = 'train'
model_data.loc[development.index[val_local], 'split'] = 'validation'
assert model_data.groupby('spatial_group').split.nunique().max() == 1
assert model_data.GEOID.is_unique
model_data.drop(columns='geometry').to_csv(RUN / 'model_data_with_split.csv', index=False)
display(model_data.groupby('split').agg(tracts=('GEOID', 'size'), geographic_groups=('spatial_group', 'nunique')))
fig, ax = plt.subplots(figsize=(6, 7))
mapped.plot(ax=ax, color='#eeeeee', edgecolor='white', linewidth=0.2)
colors = {'train': '#346b9c', 'validation': '#e5a545', 'test': '#9b6ba5'}
from matplotlib.patches import Patch
for split, color in colors.items():
    model_data.loc[model_data.split == split].to_crs(26918).plot(ax=ax, color=color, edgecolor='white', linewidth=0.2)
ax.legend(handles=[Patch(facecolor=color, label=split.title()) for split, color in colors.items()], loc='lower right')
ax.set_title('Fixed geographic split | 3 km grid groups')
ax.set_axis_off()
fig.savefig(RUN / 'geographic_split.png', dpi=180, bbox_inches='tight')
plt.show()

# %%
train = model_data.loc[model_data.split == 'train']
validation = model_data.loc[model_data.split == 'validation']
features = {
    'without_income': ['population_density', 'zero_vehicle_share'],
    'with_income': ['population_density', 'zero_vehicle_share', 'income'],
}
results = []
fitted = {}
for variant, cols in features.items():
    candidates = {'linear': make_pipeline(StandardScaler(), LinearRegression())}
    if variant == 'without_income':
        candidates['mean_baseline'] = DummyRegressor(strategy='mean')
    for depth in [4, None]:
        for leaf in [3, 8]:
            name = f'random_forest_depth_{depth}_leaf_{leaf}'
            candidates[name] = RandomForestRegressor(n_estimators=200, max_depth=depth,
                min_samples_leaf=leaf, random_state=SEED, n_jobs=2)
    for name, model in candidates.items():
        model.fit(train[cols], train.stop_density)
        predicted = model.predict(validation[cols])
        result = {'variant': variant, 'model': name,
            'validation_mae': mean_absolute_error(validation.stop_density, predicted),
            'validation_r2': r2_score(validation.stop_density, predicted),
            'negative_predictions': int((predicted < 0).sum())}
        results.append(result)
        fitted[(variant, name)] = (model, cols)
scores = pd.DataFrame(results).sort_values(['validation_mae', 'model', 'variant']).reset_index(drop=True)
scores.to_csv(RUN / 'validation_model_comparison.csv', index=False)
display(scores.round(3))
print('Held-out test evaluation: not run.')
print('Validation is used for model development; it is not the final performance estimate.')
import joblib
joblib.dump({'models': fitted, 'seed': SEED, 'test_evaluated': False}, RUN / 'development_models.joblib')

audit = {
    'reference_week': ['2025-03-24', '2025-03-30'], 'route_types': [3, 11],
    'tracts_total': len(table), 'model_eligible_tracts': len(model_data),
    'income_unavailable_tracts': int(table.income.isna().sum()),
    'philadelphia_unique_bus_stops': len(assigned), 'regional_unique_bus_stops': len(points),
    'zero_stop_tracts': int((table.bus_stop_count == 0).sum()),
    'boundary_stop_count': int(boundary.stop_id.nunique()),
    'outside_stops_within_100m': len(near_outside),
    'splits': model_data.split.value_counts().to_dict(),
    'test_evaluated': False, 'grid_size_m': 3000, 'random_seed': SEED,
    'best_validation_candidate': scores.iloc[0].to_dict(),
}
(RUN / 'data_audit.json').write_text(json.dumps(audit, indent=2))
print(json.dumps(audit, indent=2))

# %%
import shutil
selected = [('without_income', 'mean_baseline')]
for variant in features:
    selected.append((variant, 'linear'))
    best_rf = scores.loc[(scores.variant == variant) & scores.model.str.startswith('random_forest')].iloc[0]
    selected.append((variant, str(best_rf.model)))
primary = (str(scores.iloc[0].variant), str(scores.iloc[0].model))
protocol = {
    'seed': SEED, 'grid_size_m': 3000, 'training_tracts': len(train),
    'validation_tracts': len(validation), 'test_tracts': int((model_data.split == 'test').sum()),
    'models': [{'variant': v, 'model': m, 'features': features[v]} for v, m in selected],
    'primary_model_by_validation_mae': list(primary),
    'selection_rule': 'Lowest validation MAE, with deterministic name tie-breaking',
    'refit_on_validation': False, 'clip_negative_predictions': False,
    'test_tuning': False, 'frozen_at_utc': datetime.now(timezone.utc).isoformat()
}
(RUN / 'evaluation_protocol.json').write_text(json.dumps(protocol, indent=2))
shutil.copy2(CACHE / 'download_manifest.json', RUN / 'source_manifest.json')
for a in ['train', 'validation', 'test']:
    for b in ['train', 'validation', 'test']:
        if a != b:
            assert set(model_data.loc[model_data.split == a, 'spatial_group']).isdisjoint(
                model_data.loc[model_data.split == b, 'spatial_group'])
print(json.dumps(protocol, indent=2))

# %%
test = model_data.loc[model_data.split == 'test'].copy()
test_predictions = test[['GEOID', 'spatial_group', 'stop_density', 'income']].copy()
final_rows = []
for variant, name in selected:
    model, cols = fitted[(variant, name)]
    predicted = model.predict(test[cols])
    key = variant + '__' + name
    test_predictions[key] = predicted
    row = scores.loc[(scores.variant == variant) & (scores.model == name)].iloc[0].to_dict()
    row.update(test_mae=float(mean_absolute_error(test.stop_density, predicted)),
               test_r2=float(r2_score(test.stop_density, predicted)),
               test_negative_predictions=int((predicted < 0).sum()),
               primary_model=(variant, name) == primary,
               test_tracts=len(test))
    final_rows.append(row)
final_scores = pd.DataFrame(final_rows)
final_scores.to_csv(RUN / 'final_model_comparison.csv', index=False)
test_predictions.to_csv(RUN / 'test_predictions.csv', index=False)
joblib.dump({'models': {key: fitted[key] for key in selected}, 'protocol': protocol}, RUN / 'final_models.joblib')
audit['test_evaluated'] = True
audit['test_model_count'] = len(selected)
(RUN / 'data_audit.json').write_text(json.dumps(audit, indent=2))
display(final_scores.round(4))
primary_row = final_scores.loc[final_scores.primary_model].iloc[0]
print('Primary model selected on validation:', primary)
print('Test MAE:', round(primary_row.test_mae, 4), 'stops per land km²')
print('Test R-squared:', round(primary_row.test_r2, 4))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
labels = ['Mean', 'Linear without income', 'RF without income', 'Linear with income', 'RF with income']
x = np.arange(len(final_scores))
axes[0].barh(x - 0.18, final_scores.validation_mae, height=0.35, label='Validation', color='#95adc3')
axes[0].barh(x + 0.18, final_scores.test_mae, height=0.35, label='Test', color='#245a78')
axes[0].set_yticks(x, labels)
axes[0].invert_yaxis()
axes[0].set(xlabel='MAE (stops per land km²)', title='Validation and test performance')
axes[0].legend()
pred = test_predictions[primary[0] + '__' + primary[1]]
axes[1].scatter(test.stop_density, pred, alpha=0.7, color='#245a78', s=22)
limit = max(test.stop_density.max(), pred.max()) * 1.05
axes[1].plot([0, limit], [0, limit], '--', color='gray')
axes[1].set(xlabel='Observed stops per land km²', ylabel='Predicted stops per land km²', title='Primary model on 101 test tracts')
fig.tight_layout()
fig.savefig(RUN / 'test_performance.png', dpi=180)
plt.show()

residuals = test.to_crs(26918).copy()
residuals['residual'] = pred.to_numpy() - test.stop_density.to_numpy()
fig, ax = plt.subplots(figsize=(6, 7))
mapped.plot(ax=ax, color='#eeeeee', edgecolor='white', linewidth=0.2)
bound = float(residuals.residual.abs().max())
residuals.plot(column='residual', ax=ax, cmap='RdBu_r', vmin=-bound, vmax=bound,
               edgecolor='white', linewidth=0.3, legend=True,
               legend_kwds={'label': 'Predicted minus observed stops per land km²', 'shrink': 0.6})
ax.set_title('Primary model errors in the test areas')
ax.set_axis_off()
fig.savefig(RUN / 'test_residual_map.png', dpi=180, bbox_inches='tight')
plt.show()

pairs = []
for family in ['linear', 'random_forest']:
    subset = final_scores.loc[final_scores.model.str.startswith(family)]
    a = subset.loc[subset.variant == 'without_income'].iloc[0]
    b = subset.loc[subset.variant == 'with_income'].iloc[0]
    pairs.append({'family': family, 'test_mae_without_income': float(a.test_mae),
                  'test_mae_with_income': float(b.test_mae),
                  'mae_reduction': float(a.test_mae - b.test_mae),
                  'mae_reduction_percent': float(100 * (a.test_mae - b.test_mae) / a.test_mae)})
pd.DataFrame(pairs).to_csv(RUN / 'income_predictive_value.csv', index=False)
display(pd.DataFrame(pairs).round(4))
print('Saved analysis:', RUN)
(ROOT / 'latest_run.txt').write_text(str(RUN.relative_to(ROOT)))
