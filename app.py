from flask import Flask, render_template, jsonify, request, Response, redirect, url_for
from urllib.parse import quote as url_quote
import requests
import re
import numpy as np
import math
import subprocess
import sys
import threading
import time
import traceback
import os
import io
import json
import logging
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Structured logging — replaces ad-hoc logger.info() statements throughout the
# module. Gunicorn captures stdout/stderr on Render, so the StreamHandler is
# all we need; level + format come from LOG_LEVEL / LOG_FORMAT env vars when
# set (useful for debug runs without code changes).
_LOG_LEVEL = os.environ.get('LOG_LEVEL', 'INFO').upper()
_LOG_FORMAT = os.environ.get('LOG_FORMAT', '%(asctime)s [%(levelname)s] %(message)s')
logging.basicConfig(level=getattr(logging, _LOG_LEVEL, logging.INFO),
                    format=_LOG_FORMAT)
logger = logging.getLogger('surf_dash')


def _retry_request(request_fn, max_retries=2):
    """
    Retry wrapper for HTTP requests.
    Calls request_fn() up to (1 + max_retries) times.
    Retries on 5xx responses, connection errors, and timeouts.
    Does NOT retry on 4xx (client) errors.
    Returns the response on success; re-raises the last exception on failure.
    """
    last_exc = None
    last_resp = None
    for attempt in range(1 + max_retries):
        try:
            resp = request_fn()
            if resp.status_code < 500:
                return resp
            # 5xx — retry
            last_resp = resp
            if attempt < max_retries:
                logger.info(f"  Retry {attempt+1}/{max_retries}: HTTP {resp.status_code}")
                time.sleep(1)
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_exc = exc
            last_resp = None
            if attempt < max_retries:
                logger.info(f"  Retry {attempt+1}/{max_retries}: {type(exc).__name__}")
                time.sleep(1)
    if last_exc is not None:
        raise last_exc
    return last_resp


# Initialize Flask app
app = Flask(__name__)

def get_version():
    """Read version from VERSION file, falling back to git tag."""
    version_file = os.path.join(os.path.dirname(__file__), 'VERSION')
    try:
        with open(version_file) as f:
            return f.read().strip()
    except FileNotFoundError:
        pass
    try:
        return subprocess.check_output(
            ['git', 'describe', '--tags', '--abbrev=0'],
            stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return 'v0.1.0'

APP_VERSION = get_version()

def _load_cameras():
    """Load surf cameras from surf_cameras.json."""
    cam_file = os.path.join(os.path.dirname(__file__), 'surf_cameras.json')
    try:
        with open(cam_file) as f:
            cams = json.load(f)
        logger.info(f"Loaded {len(cams)} surf cameras")
        return cams
    except Exception as e:
        logger.warning(f"Warning: could not load surf_cameras.json: {e}")
        return []

SURFCHEX_CAMERAS = _load_cameras()

def _load_youtube_cams():
    """Load approved YouTube live surf cams from youtube_cams.json.

    Only streams whose owners allow embedding are approved into this file
    (enforced by scripts/youtube_cam_scan.py). They render through the
    official youtube-nocookie iframe player, so the video is always served
    by YouTube with the owner's branding, ads, and channel link intact.
    """
    path = os.path.join(os.path.dirname(__file__), 'youtube_cams.json')
    try:
        with open(path) as f:
            data = json.load(f)
        cams = data.get('cams', [])
        logger.info(f"Loaded {len(cams)} YouTube cams")
        return cams
    except Exception as e:
        logger.warning(f"Warning: could not load youtube_cams.json: {e}")
        return []

YOUTUBE_CAMERAS = _load_youtube_cams()

def slugify(name):
    """Convert location name to URL slug: lowercase, strip non-alphanumeric, hyphenate."""
    s = name.lower().strip()
    s = re.sub(r'[^a-z0-9]+', '-', s)
    s = s.strip('-')
    return s

def _build_location_index():
    """Build slug->location lookup from cameras, deduplicating by lat/lon."""
    by_slug = {}
    seen_coords = set()
    for cam in SURFCHEX_CAMERAS:
        key = (round(cam['lat'], 4), round(cam['lon'], 4))
        if key in seen_coords:
            continue
        seen_coords.add(key)
        slug = slugify(cam['name'])
        if slug not in by_slug:
            by_slug[slug] = {
                'name': cam['name'],
                'lat': cam['lat'],
                'lon': cam['lon'],
                'slug': slug,
                'state': cam.get('state'),
                # Break-type metadata (optional, hand-curated over time).
                # spot_type: 'beach' | 'reef' | 'point' | 'jetty' | 'pier'
                # optimal_tide: 'low' | 'mid' | 'high' | 'any'
                # shelf_depth_m: rough depth ~1-2km offshore (for Phase 4 shoaling)
                'spot_type': cam.get('spot_type'),
                'optimal_tide': cam.get('optimal_tide'),
                'shelf_depth_m': cam.get('shelf_depth_m'),
            }
    return by_slug

LOCATION_BY_SLUG = _build_location_index()
# Reverse lookup: (rounded_lat, rounded_lon) -> slug
SLUG_BY_COORDS = {(round(loc['lat'], 4), round(loc['lon'], 4)): slug for slug, loc in LOCATION_BY_SLUG.items()}
logger.info(f"Built {len(LOCATION_BY_SLUG)} location slugs")

def _load_ndbc_stations():
    """Load NDBC buoy stations from ndbc_stations.json."""
    path = os.path.join(os.path.dirname(__file__), 'ndbc_stations.json')
    try:
        with open(path) as f:
            stations = json.load(f)
        logger.info(f"Loaded {len(stations)} NDBC stations")
        return stations
    except Exception as e:
        logger.warning(f"Warning: could not load ndbc_stations.json: {e}")
        return []

def _load_cdip_stations():
    """Load CDIP buoy stations from cdip_stations.json."""
    path = os.path.join(os.path.dirname(__file__), 'cdip_stations.json')
    try:
        with open(path) as f:
            stations = json.load(f)
        logger.info(f"Loaded {len(stations)} CDIP stations")
        return stations
    except Exception as e:
        logger.warning(f"Warning: could not load cdip_stations.json: {e}")
        return []

NDBC_STATIONS = _load_ndbc_stations()
CDIP_STATIONS = _load_cdip_stations()


def _load_coastline_data():
    """Load preprocessed coastline data from coastline_data.npz."""
    path = os.path.join(os.path.dirname(__file__), 'coastline_data.npz')
    try:
        data = np.load(path)
        result = {
            'seg_start': data['seg_start'],     # (N, 2) [lat, lon]
            'seg_end': data['seg_end'],          # (N, 2) [lat, lon]
            'seg_mid': data['seg_mid'],          # (N, 2) [lat, lon]
            'land_vertices': data['land_vertices'],       # (M, 2)
            'land_parts_offsets': data['land_parts_offsets'],  # (P+1,)
            'land_bboxes': data['land_bboxes'],           # (P, 4) [lat_min, lat_max, lon_min, lon_max]
        }
        logger.info(f"Loaded coastline data: {len(result['seg_start'])} segments, "
              f"{len(result['land_bboxes'])} land polygons")
        return result
    except Exception as e:
        logger.warning(f"Warning: could not load coastline_data.npz: {e}")
        return None

COASTLINE_DATA = _load_coastline_data()


def _vectorized_haversine(lat1, lon1, lat2_arr, lon2_arr):
    """Haversine distance from (lat1, lon1) to arrays of (lat2, lon2). Returns km."""
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2_arr)
    lon2_r = np.radians(lon2_arr)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _bearing(lat1, lon1, lat2, lon2):
    """Initial bearing from (lat1,lon1) to (lat2,lon2) in degrees [0, 360)."""
    lat1_r, lon1_r = math.radians(lat1), math.radians(lon1)
    lat2_r, lon2_r = math.radians(lat2), math.radians(lon2)
    dlon = lon2_r - lon1_r
    x = math.sin(dlon) * math.cos(lat2_r)
    y = math.cos(lat1_r) * math.sin(lat2_r) - math.sin(lat1_r) * math.cos(lat2_r) * math.cos(dlon)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def _offset_point(lat, lon, bearing_deg, dist_km):
    """Approximate point offset from (lat, lon) along bearing by dist_km."""
    # Simple flat-earth approximation good enough for ~5-10 km offsets
    bearing_rad = math.radians(bearing_deg)
    dlat = (dist_km / 111.32) * math.cos(bearing_rad)
    dlon = (dist_km / (111.32 * math.cos(math.radians(lat)))) * math.sin(bearing_rad)
    return lat + dlat, lon + dlon


def _point_to_segment_distance(plat, plon, slat1, slon1, slat2, slon2):
    """Approximate distance (km) from point to line segment using flat-earth projection."""
    cos_lat = math.cos(math.radians(plat))
    # Project to km-scale flat coordinates
    px = (plon - slon1) * 111.32 * cos_lat
    py = (plat - slat1) * 111.32
    sx = (slon2 - slon1) * 111.32 * cos_lat
    sy = (slat2 - slat1) * 111.32
    seg_len_sq = sx * sx + sy * sy
    if seg_len_sq < 1e-12:
        return math.sqrt(px * px + py * py)
    t = max(0.0, min(1.0, (px * sx + py * sy) / seg_len_sq))
    dx = px - t * sx
    dy = py - t * sy
    return math.sqrt(dx * dx + dy * dy)


def _point_in_polygon(plat, plon, verts_lat, verts_lon):
    """Ray-casting point-in-polygon test."""
    n = len(verts_lat)
    inside = False
    j = n - 1
    for i in range(n):
        yi, yj = verts_lat[i], verts_lat[j]
        xi, xj = verts_lon[i], verts_lon[j]
        if ((yi > plat) != (yj > plat)) and \
           (plon < (xj - xi) * (plat - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _point_in_land(plat, plon, coastline_data):
    """Check if a point is inside any land polygon, using bounding box pre-filtering."""
    bboxes = coastline_data['land_bboxes']
    offsets = coastline_data['land_parts_offsets']
    verts = coastline_data['land_vertices']

    # Vectorized bbox check
    mask = ((bboxes[:, 0] <= plat) & (plat <= bboxes[:, 1]) &
            (bboxes[:, 2] <= plon) & (plon <= bboxes[:, 3]))
    candidates = np.where(mask)[0]

    for idx in candidates:
        start = offsets[idx]
        end = offsets[idx + 1]
        ring = verts[start:end]
        if _point_in_polygon(plat, plon, ring[:, 0], ring[:, 1]):
            return True
    return False


def compute_beach_facing_direction(lat, lon):
    """Compute the compass direction a beach faces at (lat, lon).

    Returns dict with beach_facing_direction, coastline_bearing,
    distance_to_coast_km, confidence — or None if inland / data unavailable.
    """
    if COASTLINE_DATA is None:
        return None

    seg_mid = COASTLINE_DATA['seg_mid']
    seg_start = COASTLINE_DATA['seg_start']
    seg_end = COASTLINE_DATA['seg_end']

    # 1. Coarse filter: bounding box on midpoints within ~2 degrees
    BOX_DEG = 2.0
    mask = ((np.abs(seg_mid[:, 0] - lat) < BOX_DEG) &
            (np.abs(seg_mid[:, 1] - lon) < BOX_DEG))
    candidates = np.where(mask)[0]

    if len(candidates) == 0:
        # Widen search to 5 degrees
        BOX_DEG = 5.0
        mask = ((np.abs(seg_mid[:, 0] - lat) < BOX_DEG) &
                (np.abs(seg_mid[:, 1] - lon) < BOX_DEG))
        candidates = np.where(mask)[0]
        if len(candidates) == 0:
            return None  # Truly inland or far from any coast

    # 2. Vectorized haversine to candidate midpoints
    dists = _vectorized_haversine(lat, lon,
                                  seg_mid[candidates, 0],
                                  seg_mid[candidates, 1])

    # Reject if nearest coast is > 200 km
    min_dist = float(np.min(dists))
    if min_dist > 200:
        return None

    # 3. Fine rank: point-to-segment distance for top ~20
    top_k = min(20, len(candidates))
    top_indices = np.argpartition(dists, top_k)[:top_k]

    best_dist = float('inf')
    best_seg_idx = None
    for idx in top_indices:
        ci = candidates[idx]
        d = _point_to_segment_distance(
            lat, lon,
            float(seg_start[ci, 0]), float(seg_start[ci, 1]),
            float(seg_end[ci, 0]), float(seg_end[ci, 1])
        )
        if d < best_dist:
            best_dist = d
            best_seg_idx = ci

    # 4. Tangent bearing along nearest segment
    s0_lat, s0_lon = float(seg_start[best_seg_idx, 0]), float(seg_start[best_seg_idx, 1])
    s1_lat, s1_lon = float(seg_end[best_seg_idx, 0]), float(seg_end[best_seg_idx, 1])
    coastline_bearing = _bearing(s0_lat, s0_lon, s1_lat, s1_lon)

    # 5. Two perpendicular candidates (±90° from coastline)
    perp_a = (coastline_bearing + 90) % 360
    perp_b = (coastline_bearing - 90) % 360

    # 6. Ocean/land disambiguation: sample test points along each perpendicular
    for offset_km in [5, 10, 20]:
        pt_a_lat, pt_a_lon = _offset_point(lat, lon, perp_a, offset_km)
        pt_b_lat, pt_b_lon = _offset_point(lat, lon, perp_b, offset_km)

        a_land = _point_in_land(pt_a_lat, pt_a_lon, COASTLINE_DATA)
        b_land = _point_in_land(pt_b_lat, pt_b_lon, COASTLINE_DATA)

        if a_land and not b_land:
            beach_facing = perp_b
            confidence = 'high' if offset_km <= 10 else 'medium'
            break
        elif b_land and not a_land:
            beach_facing = perp_a
            confidence = 'high' if offset_km <= 10 else 'medium'
            break
        elif not a_land and not b_land:
            # Both ocean (island?) — pick direction away from nearest land bbox center
            # Fallback: use the perpendicular closest to "away from continent center"
            continue
    else:
        # All attempts inconclusive — use heuristic: pick perpendicular pointing
        # more toward equator / open ocean. This handles small islands.
        # If query point is in northern hemisphere, prefer the southward perpendicular
        if lat > 0:
            # Prefer the perpendicular with more southward component
            a_south = math.cos(math.radians(perp_a))  # cos of bearing: 1=N, -1=S
            b_south = math.cos(math.radians(perp_b))
            beach_facing = perp_a if a_south < b_south else perp_b
        else:
            a_north = math.cos(math.radians(perp_a))
            b_north = math.cos(math.radians(perp_b))
            beach_facing = perp_a if a_north > b_north else perp_b
        confidence = 'low'

    return {
        'beach_facing_direction': round(beach_facing, 1),
        'coastline_bearing': round(coastline_bearing, 1),
        'distance_to_coast_km': round(best_dist, 2),
        'confidence': confidence,
    }


# Simple time-based response cache.
# OrderedDict + lock: gunicorn runs 1 worker / 8 threads, and cache keys
# include lat/lon, so an unbounded plain dict grows forever under crawler
# traffic. LRU eviction caps memory; per-key locks stop a thundering herd
# of threads all refreshing the same expired entry against slow upstreams.
_cache = OrderedDict()
_cache_lock = threading.Lock()
_cache_key_locks = {}
_cache_bytes = 0
CACHE_TTL = 900  # 15 minutes

# Point-forecast horizon. Open-Meteo serves GFS-Wave and GFS wind to 16 days
# (384 h); NOAA tide predictions take any window. The first 7 days are the
# forecast proper; the client draws days 8-16 as a lower-confidence outlook
# and keeps the session planner inside FORECAST_CORE_HOURS.
FORECAST_DAYS = 16
FORECAST_CORE_HOURS = 168
# Open-Meteo's best_match resolves to MFWAM on most coasts: it stops at day
# 10 and carried no long-period swell train on 2026-09-02 (issue #88). GFS-Wave
# is the same model the swell map and tiles are built from, runs the full 16
# days, and its wave_period IS the spectral peak (verified against our own
# gfswave tile PERPW to 0.05 s). But against our buoys GFS-Wave scored about
# 0.50 m MAE with a -0.40 m bias, against best_match's 0.20 m / -0.09 m, after
# v0.11.123 put it first for the whole horizon (Nov 2026 audits). So the point
# forecast takes best_match for the hours it covers and GFS-Wave only for the
# tail past them, the outlook days it was added for.
OPEN_METEO_WAVE_MODEL = "ncep_gfswave025"
BASIN_CACHE_TTL = 1800  # 30 minutes (WW3 model updates ~every 6 hours)

# TWO bounds, because entries here differ in size by four orders of magnitude.
# A count alone is the wrong unit: 1000 tide predictions is a few megabytes and
# 1000 grid payloads is not survivable. The basin entry alone measures ~27 MB
# resident as boxed Python floats -- about 6.5x its JSON size, since every float
# is a 24-byte object plus an 8-byte pointer -- so a count-bounded cache was one
# crawler sweep across 145 spots away from exhausting a 2 GB instance.
CACHE_MAX_ENTRIES = 1000
CACHE_MAX_BYTES = 400 * 1024 * 1024  # 400 MB of a 2 GB instance


def _deep_size(obj, _seen=None):
    """Resident size of a cached value, following containers.

    sys.getsizeof on a nested list reports the pointer array and nothing the
    pointers lead to, which for these payloads is off by a factor of six. The
    walk is what makes the byte bound mean anything.

    Cost is proportional to the value, and it is paid on insert only -- 0.33s
    for the ~1.4M-float basin payload, microseconds for everything else. That
    lands on a path that just spent 55-100s fetching from ERDDAP, so it is
    noise; it deliberately runs OUTSIDE _cache_lock so it never blocks readers.
    """
    if _seen is None:
        _seen = set()
    marker = id(obj)
    if marker in _seen:
        return 0
    _seen.add(marker)
    size = sys.getsizeof(obj)
    if isinstance(obj, np.ndarray):
        # getsizeof on an ndarray VIEW reports only the header; nbytes is the
        # honest figure either way. Nothing caches arrays today, but the wave
        # store swap makes it possible and a silent undercount would quietly
        # unbound the byte cap.
        return size + int(obj.nbytes)
    if isinstance(obj, dict):
        for k, v in obj.items():
            size += _deep_size(k, _seen) + _deep_size(v, _seen)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            size += _deep_size(item, _seen)
    return size
# How old a forecast we will still serve when every upstream wave source is
# down (observed 2026-07-16: Open-Meteo rate limit + NOMADS gap + degraded
# ERDDAP simultaneously). A day-old forecast beats a blank dashboard.
STALE_FORECAST_MAX_AGE = 24 * 3600
# Same reasoning for the two grid endpoints: a day-old swell map is a swell
# map; a 500 is a blank panel. Served with stale/stale_at so the client can
# say so.
BASIN_STALE_MAX_AGE = 24 * 3600

def _cache_get_fresh(key, ttl):
    with _cache_lock:
        entry = _cache.get(key)
        if entry and time.time() - entry['time'] < ttl:
            _cache.move_to_end(key)
            return entry['data']
    return None

def _cache_get_stale(key, max_age):
    """Expired-but-retained cache entry, or None.

    cached() never deletes entries on expiry — they stay in the LRU until
    evicted — so the last successful response is usually still here when
    every upstream fails. Returns the raw entry ({'data', 'time'}).
    """
    with _cache_lock:
        entry = _cache.get(key)
        if entry and time.time() - entry['time'] < max_age:
            return entry
    return None

def cached(key, fn, ttl=CACHE_TTL):
    """Return cached result if fresh, otherwise call fn() and cache it.

    Only one thread refreshes a given expired key at a time; concurrent
    requests for the same key block on the per-key lock and then read the
    fresh entry instead of issuing duplicate upstream calls.
    """
    data = _cache_get_fresh(key, ttl)
    if data is not None:
        return data
    with _cache_lock:
        key_lock = _cache_key_locks.setdefault(key, threading.Lock())
    with key_lock:
        # Another thread may have refreshed while we waited on the lock
        data = _cache_get_fresh(key, ttl)
        if data is not None:
            return data
        result = fn()
        if result is not None:
            # Measured before the lock: the walk is proportional to the value
            # and there is no reason for readers to wait behind it.
            size = _deep_size(result)
            with _cache_lock:
                _cache_store(key, result, size)
        return result


def _cache_store(key, result, size):
    """Insert one entry and evict until both bounds hold. Caller holds _cache_lock."""
    global _cache_bytes
    previous = _cache.get(key)
    if previous is not None:
        _cache_bytes -= previous.get('bytes', 0)
    _cache[key] = {'data': result, 'time': time.time(), 'bytes': size}
    _cache.move_to_end(key)
    _cache_bytes += size

    # Evict oldest-first until BOTH bounds are satisfied. The len(_cache) > 1
    # guard is the important part: an entry larger than the whole budget must
    # still be cached rather than evicted to nothing. The basin payload is the
    # case -- refetching it costs 55-100s against ERDDAP, so declining to cache
    # it would turn a memory bound into an availability problem, which is a
    # strictly worse trade than briefly exceeding the budget.
    while (len(_cache) > CACHE_MAX_ENTRIES or _cache_bytes > CACHE_MAX_BYTES) \
            and len(_cache) > 1:
        evicted_key, evicted = _cache.popitem(last=False)
        _cache_bytes -= evicted.get('bytes', 0)
        _cache_key_locks.pop(evicted_key, None)

    if _cache_bytes > CACHE_MAX_BYTES:
        # One entry, still over. Worth saying out loud rather than silently
        # holding more than the budget claims.
        logger.warning(
            f"Cache holds {_cache_bytes / 1048576:.0f} MB in a single entry "
            f"('{key}'), over the {CACHE_MAX_BYTES / 1048576:.0f} MB budget")

    # Keys whose fn() kept failing never enter _cache, so their locks aren't
    # reaped by eviction — prune separately.
    if len(_cache_key_locks) > 2 * CACHE_MAX_ENTRIES:
        for k in [k for k in _cache_key_locks if k not in _cache]:
            _cache_key_locks.pop(k, None)

DEFAULT_LAT = 34.42711
DEFAULT_LON = -77.54608

def validate_lat_lon():
    """Parse and validate lat/lon from request args. Returns (lat, lon) or a 400 Response."""
    lat = request.args.get('lat', DEFAULT_LAT, type=float)
    lon = request.args.get('lon', DEFAULT_LON, type=float)
    if not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
        return jsonify({"error": "lat must be between -90 and 90, lon must be between -180 and 180."}), 400
    return lat, lon

def _enrich_in_parallel(forecast, latitude, longitude):
    """Run temperature and wind enrichment concurrently.

    The two functions hit independent Open-Meteo endpoints (Weather + Marine)
    and touch disjoint keys on the forecast list, so they're safe to fan out.
    Cuts cold-cache forecast latency by roughly the longer-of-two call time
    instead of the sum.
    """
    from concurrent.futures import ThreadPoolExecutor
    location_tz = 'UTC'
    with ThreadPoolExecutor(max_workers=2) as executor:
        f_temp = executor.submit(_enrich_with_temperatures, forecast, latitude, longitude)
        f_wind = executor.submit(_enrich_with_wind, forecast, latitude, longitude)
        try:
            location_tz = f_temp.result() or 'UTC'
        except Exception as e:
            logger.warning(f'Temperature enrichment failed in parallel fetch: {e}')
        try:
            f_wind.result()
        except Exception as e:
            logger.warning(f'Wind enrichment failed in parallel fetch: {e}')
    return location_tz


# US state -> IANA timezone for the timezone fallback. All current spots
# resolve unambiguously except FL (panhandle is Central; our FL spots are
# Eastern-side) and TX/AL which are Central.
_STATE_TIMEZONES = {
    'NJ': 'America/New_York', 'VA': 'America/New_York', 'NC': 'America/New_York',
    'SC': 'America/New_York', 'NY': 'America/New_York', 'DE': 'America/New_York',
    'MD': 'America/New_York', 'GA': 'America/New_York', 'FL': 'America/New_York',
    'ME': 'America/New_York', 'NH': 'America/New_York', 'RI': 'America/New_York',
    'TX': 'America/Chicago', 'AL': 'America/Chicago',
    'OR': 'America/Los_Angeles', 'CA': 'America/Los_Angeles',
    'WA': 'America/Los_Angeles',
    'HI': 'Pacific/Honolulu',
    # Great Lakes states
    'WI': 'America/Chicago', 'IL': 'America/Chicago', 'MN': 'America/Chicago',
    'MI': 'America/Detroit', 'OH': 'America/New_York', 'PA': 'America/New_York',
    'PR': 'America/Puerto_Rico',
}


def _fallback_timezone(latitude, longitude):
    """Resolve a location timezone without the Open-Meteo weather API.

    The normal path gets the IANA zone from Open-Meteo's timezone=auto; when
    that API is rate-limited the dashboard would otherwise fall back to UTC
    and render chart times wrong. Known spots resolve via their state;
    unknown coords use rough US longitude bands.
    """
    slug = SLUG_BY_COORDS.get((round(latitude, 4), round(longitude, 4)))
    if slug:
        tz = _STATE_TIMEZONES.get((LOCATION_BY_SLUG.get(slug) or {}).get('state'))
        if tz:
            return tz
    if longitude < -135:
        return 'Pacific/Honolulu' if latitude < 25 else 'America/Anchorage'
    if longitude < -115:
        return 'America/Los_Angeles'
    if longitude < -102:
        return 'America/Denver'
    if longitude < -87.5:
        return 'America/Chicago'
    if longitude < -60:
        return 'America/New_York'
    return 'UTC'


def get_point_weather_data(latitude, longitude):
    """
    Fetches wave and wind forecast for a single point.
    Uses NOMADS GFS-Wave Atlantic 0.16deg if in coverage, falls back to
    Open-Meteo Marine, then to WW3 waves + GFS wind via ERDDAP.
    Enriches result with air and water temperature from Open-Meteo.
    Returns dict with 'forecast', 'location_timezone', and 'source' keys.
    """
    if _in_gfswave_atlantic_coverage(latitude, longitude):
        try:
            result = _get_point_from_nomads(latitude, longitude)
            if result:
                location_tz = _enrich_in_parallel(result, latitude, longitude)
                if location_tz == 'UTC':
                    location_tz = _fallback_timezone(latitude, longitude)
                return {"forecast": result, "location_timezone": location_tz, "source": "NOMADS"}
            logger.warning("NOMADS point forecast returned no data, falling back to Open-Meteo Marine")
        except Exception as e:
            logger.warning(f"NOMADS point forecast failed, falling back to Open-Meteo Marine: {e}")
            traceback.print_exc()
    result, source = _get_point_from_open_meteo(latitude, longitude)
    if result:
        location_tz = _enrich_in_parallel(result, latitude, longitude)
        if location_tz == 'UTC':
            location_tz = _fallback_timezone(latitude, longitude)
        return {"forecast": result, "location_timezone": location_tz, "source": source}

    # Open-Meteo Marine returned nothing — typically Render's shared egress IP
    # is over Open-Meteo's per-IP rate limit (a fast 4xx, not a timeout). Fall
    # back to WW3 waves + GFS wind via ERDDAP, an independent provider that
    # keeps serving when Open-Meteo is throttling us. Without this the point
    # forecast 500s and Current Conditions / charts / planner all go dark.
    logger.warning("Open-Meteo Marine point forecast failed, falling back to ERDDAP WW3")
    try:
        result = _get_point_from_erddap(latitude, longitude)
        if result:
            # ERDDAP already supplies wind; enrichment adds temperatures and
            # only backfills wind hours that are still missing (it won't
            # clobber the values ERDDAP set).
            location_tz = _enrich_in_parallel(result, latitude, longitude)
            if location_tz == 'UTC':
                location_tz = _fallback_timezone(latitude, longitude)
            return {"forecast": result, "location_timezone": location_tz, "source": "WW3-ERDDAP"}
    except Exception as e:
        logger.warning(f"ERDDAP point forecast fallback failed: {e}")
        traceback.print_exc()
    return None


# Open-Meteo's WEATHER API rate-limits per IP, and Render's shared egress
# sits over that limit chronically — 200 from a residential IP and 429 from
# the server in the same minute is the documented signature. The marine API
# is a separate pool and keeps working. A chronic 429 is not worth re-paying
# ~10s per cold forecast to rediscover, so after any 429 the weather API is
# skipped entirely for a cooldown and the fallbacks run immediately.
OPENMETEO_WEATHER_COOLDOWN_S = 600
_om_weather_block = {'until': 0.0}
_om_weather_lock = threading.Lock()


def _om_weather_available():
    with _om_weather_lock:
        return time.monotonic() >= _om_weather_block['until']


def _om_weather_note(resp):
    """Record a weather-API response; a 429 starts the cooldown."""
    if resp is not None and resp.status_code == 429:
        with _om_weather_lock:
            _om_weather_block['until'] = time.monotonic() + OPENMETEO_WEATHER_COOLDOWN_S
        logger.warning("Open-Meteo weather returned 429 — skipping it for "
                       f"{OPENMETEO_WEATHER_COOLDOWN_S}s")


def _enrich_with_temperatures(forecast, latitude, longitude):
    """
    Fetch current air temperature (Open-Meteo Weather) and sea surface
    temperature (Open-Meteo Marine) and add them to the first forecast entry.
    Non-critical — silently skips on failure.
    Returns the IANA timezone string for the location (e.g. 'America/New_York').
    """
    location_tz = "UTC"
    try:
        # Air temperature (also resolves IANA timezone via timezone=auto).
        # This one call is EXEMPT from the 429 cooldown, deliberately: the
        # cooldown exists to stop the 16-day hourly wind call paying ~10s per
        # cold forecast, but this current-conditions request costs ~0.5s
        # even when it 429s (_retry_request never retries 4xx), and the rate
        # limit is intermittent -- gating it behind the cooldown turned
        # "air temp missing sometimes" into "air temp missing always"
        # (168/168 null hours in production, 2026-08-25), because every
        # request that could have landed in a 200 window was itself skipped.
        # It still NOTES 429s so the wind call stays protected.
        air_temp = None
        resp = _retry_request(lambda: requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": latitude, "longitude": longitude,
                    "current": "temperature_2m", "timezone": "auto"},
            timeout=10
        ))
        _om_weather_note(resp)
        if resp.ok:
            air_data = resp.json()
            air_temp = air_data.get("current", {}).get("temperature_2m")
            location_tz = air_data.get("timezone", "UTC")

        # Sea surface temperature
        water_temp = None
        resp = _retry_request(lambda: requests.get(
            "https://marine-api.open-meteo.com/v1/marine",
            params={"latitude": latitude, "longitude": longitude,
                    "current": "sea_surface_temperature"},
            timeout=10
        ))
        if resp.ok:
            water_temp = resp.json().get("current", {}).get("sea_surface_temperature")

        if forecast:
            # Don't clobber a value the ERDDAP wind fallback may have set
            # concurrently (it fills air_temperature when this call fails)
            if air_temp is not None or forecast[0].get("air_temperature") is None:
                forecast[0]["air_temperature"] = air_temp
            if water_temp is not None or forecast[0].get("water_temperature") is None:
                forecast[0]["water_temperature"] = water_temp
            logger.info(f"  Temperatures: air={air_temp}°C, water={water_temp}°C")
    except Exception as e:
        logger.warning(f"  Temperature fetch failed (non-critical): {e}")
    return location_tz


def _enrich_with_wind(forecast, latitude, longitude):
    """
    Replace wind_speed / wind_direction in the forecast list with Open-Meteo
    hourly data.  Keeps existing (NOMADS / Open-Meteo) values for any hours where
    Open-Meteo data is missing or the request fails entirely.
    Non-critical — silently skips on failure.
    """
    try:
        if not _om_weather_available():
            # Chronic 429 window: do not pay ~10s to rediscover it — go
            # straight to the fallbacks, cheapest first.
            _enrich_wind_fallbacks(forecast, latitude, longitude)
            return
        resp = _retry_request(lambda: requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": latitude, "longitude": longitude,
                "hourly": "wind_speed_10m,wind_direction_10m",
                "wind_speed_unit": "kmh",
                "timezone": "UTC",
                "forecast_days": FORECAST_DAYS,
            },
            timeout=10,
        ))
        _om_weather_note(resp)
        if not resp.ok:
            logger.warning(f"  Open-Meteo wind request failed (HTTP {resp.status_code}), trying fallbacks")
            _enrich_wind_fallbacks(forecast, latitude, longitude)
            return
        om = resp.json().get("hourly", {})
        om_times = om.get("time", [])
        om_ws = om.get("wind_speed_10m", [])
        om_wd = om.get("wind_direction_10m", [])
        # Build time-keyed lookup (Open-Meteo returns "2025-03-01T00:00")
        om_lookup = {}
        for idx, t_str in enumerate(om_times):
            om_lookup[t_str] = idx
        matched = 0
        for entry in forecast:
            # forecast times are "2025-03-01T00:00Z" (UTC); Open-Meteo uses "2025-03-01T00:00"
            key = entry["time"].rstrip("Z")
            if key in om_lookup:
                oi = om_lookup[key]
                if oi < len(om_ws) and om_ws[oi] is not None:
                    entry["wind_speed"] = round(float(om_ws[oi]), 1)
                if oi < len(om_wd) and om_wd[oi] is not None:
                    entry["wind_direction"] = round(float(om_wd[oi]), 1)
                matched += 1
        logger.info(f"  Open-Meteo wind: matched {matched}/{len(forecast)} hours")
        if matched == 0:
            _enrich_wind_fallbacks(forecast, latitude, longitude)
    except Exception as e:
        logger.warning(f"  Open-Meteo wind fetch failed (non-critical): {e}")
        try:
            _enrich_wind_fallbacks(forecast, latitude, longitude)
        except Exception as e2:
            logger.warning(f"  wind fallbacks also failed: {e2}")


def _wind_gaps(forecast):
    return any(e.get('wind_speed') is None for e in forecast)


def _enrich_wind_fallbacks(forecast, latitude, longitude):
    """Fill missing wind columns from every fallback that can contribute.

    ADDITIVE, not either/or -- the first version returned after the tile
    fallback succeeded, and the tile only covers hourly f000-f120 of the
    current cycle. Hours already past when the cycle started and the day-6/7
    tail stayed None (45 null hours per spot, live, 2026-08-25), which read
    as missing wind -- and through the chart's blank tooltip rows, as
    missing everything -- whenever the weather API was in a 429 window.
    Order is cost: tile (RAM), basin store (RAM, 3-hourly 2-degree --
    coarse, honest for a far tail), then ERDDAP (breaker-bounded, an
    instant no-op while the breaker is open).
    """
    _enrich_wind_from_tile(forecast, latitude, longitude)
    if _wind_gaps(forecast):
        _enrich_wind_from_basin_store(forecast, latitude, longitude)
    if _wind_gaps(forecast):
        _enrich_wind_from_erddap(forecast, latitude, longitude)


def _enrich_wind_from_basin_store(forecast, latitude, longitude):
    """Backfill from the basin store's 3-hourly global wind (2-degree).

    Coarser than everything else in the chain, so it runs only for hours the
    tile could not reach -- in practice the f120+ tail, where a 2-degree
    GFS-pooled value is at least as honest as any 6-day point forecast.
    Nearest 3-hourly frame within 90 minutes; hours before the cycle stay
    None for the ERDDAP/weather paths to claim.
    """
    store = _wave_store_fresh()
    if store is None:
        return False
    cell = _nearest_ocean_cell(store, latitude, longitude)
    if cell is None:
        return False
    ri, ci = cell
    times = store['times']
    wind = store['wind'][:, ri, ci].astype(np.float32)
    wdir = store['wdir'][:, ri, ci].astype(np.float32)
    filled = 0
    for entry in forecast:
        if entry.get('wind_speed') is not None:
            continue
        try:
            t = datetime.strptime(entry['time'], '%Y-%m-%dT%H:%MZ') \
                .replace(tzinfo=timezone.utc).timestamp()
        except (ValueError, KeyError):
            continue
        idx = int(np.clip(np.searchsorted(times, t), 0, len(times) - 1))
        if idx > 0 and abs(float(times[idx - 1]) - t) < abs(float(times[idx]) - t):
            idx -= 1
        if abs(float(times[idx]) - t) > 5400:
            continue
        if np.isfinite(wind[idx]):
            entry['wind_speed'] = round(float(wind[idx]), 1)
            filled += 1
        if np.isfinite(wdir[idx]):
            entry['wind_direction'] = round(float(wdir[idx]), 1)
    if filled:
        logger.info(f"  Wind backfilled from basin store: {filled} hours")
    return filled > 0


def _enrich_wind_from_tile(forecast, latitude, longitude):
    """Backfill missing wind columns from the wave-store tile in RAM.

    The tile carries the same GFS surface wind the ERDDAP fallback used to
    fetch over HTTP -- gfswave files include WIND/WDIR -- so when the store
    is warm this replaces an 8-18s upstream call with an array lookup.
    Returns True when it filled anything.
    """
    tile = _load_wave_tile(*_tile_key_for(latitude, longitude))
    if tile is None:
        return False
    lats, lons = tile['lats'], tile['lons']
    if not (lats[0] <= latitude <= lats[-1] and lons[0] <= longitude <= lons[-1]):
        return False
    ri = int(np.clip(np.searchsorted(lats, latitude), 1, len(lats) - 1))
    ci = int(np.clip(np.searchsorted(lons, longitude), 1, len(lons) - 1))
    times = tile['times']

    def sample(key, t_idx):
        # nearest cell first, then a small spiral for shoreline points whose
        # nearest cell is land (same reason the client has
        # sampleGridNearestValid)
        for radius in range(0, 4):
            r0, r1 = max(0, ri - radius), min(len(lats), ri + radius + 1)
            c0, c1 = max(0, ci - radius), min(len(lons), ci + radius + 1)
            window = tile[key][t_idx, r0:r1, c0:c1].astype(np.float32)
            finite = window[np.isfinite(window)]
            if finite.size:
                return float(finite[0])
        return None

    filled = 0
    for entry in forecast:
        if entry.get('wind_speed') is not None:
            continue
        try:
            t = datetime.strptime(entry['time'], '%Y-%m-%dT%H:%MZ') \
                .replace(tzinfo=timezone.utc).timestamp()
        except (ValueError, KeyError):
            continue
        t_idx = int(np.clip(np.searchsorted(times, t), 0, len(times) - 1))
        if abs(float(times[t_idx]) - t) > 5400:
            continue                       # tile horizon ended before this hour
        ws = sample('wind', t_idx)
        wd = sample('wdir', t_idx)
        if ws is not None:
            entry['wind_speed'] = round(ws, 1)
            filled += 1
        if wd is not None:
            entry['wind_direction'] = round(wd, 1)
    if filled:
        logger.info(f"  Wind backfilled from wave tile: {filled} hours")
    return filled > 0


# Per-host budgets for the wind ENRICHMENT chain only. Kept far below the
# grid endpoints' budgets on purpose: this runs inside a user-facing request
# that has already produced a usable forecast, so its worst case is bounded at
# ~18s rather than the ~97s that took the site down on 2026-08-25.
WIND_ENRICHMENT_TIMEOUTS = (8, 10)


def _enrich_wind_from_erddap(forecast, latitude, longitude):
    """Fallback wind + air-temperature enrichment from ERDDAP GFS.

    The Open-Meteo weather API rate-limits per IP, and Render's shared
    egress IPs can be over the limit even when our own volume is low (the
    marine API is a separate pool and keeps working). NOAA CoastWatch
    ERDDAP serves the same GFS 10m wind and 2m temperature without that
    failure mode. Fills wind_speed / wind_direction only for hours where
    they are missing; sets air_temperature on the current row if absent.
    """
    try:
        lon_360 = longitude % 360
        lat_range = f"({latitude - 0.5}):({latitude + 0.5})"
        lon_range = f"({lon_360 - 0.5}):({lon_360 + 0.5})"

        # This is the path that carries us through an Open-Meteo 429, so it is
        # the last thing that should be single-homed: on 2026-08-24 the rate
        # limit and a degraded CoastWatch landed on the same afternoon and the
        # wind column had nowhere left to go.
        #
        # The budgets are deliberately SMALL, and that was learned the hard way
        # on 2026-08-25. They used to be (30, 45), sized as though a 429 were a
        # rare incident worth waiting out. It is not: the rate limit is per-IP
        # on Render's shared egress and is effectively chronic, so every cold
        # forecast paid the full fallback cost. A cold /api/forecast took 97.8
        # seconds. With one worker and eight threads, eight cold requests took
        # the entire site down -- Render's router returned 502 for everything,
        # including /healthz, which does no I/O at all.
        #
        # Wind here is ENRICHMENT. The waves, the tides and the scoring have
        # already succeeded by this point, and the row simply goes out without
        # a wind value if this misses. Holding a request thread for a minute
        # and a half to fill one column is a trade that takes the whole site
        # offline to make one panel complete.
        try:
            wind_json = _fetch_erddap_grid_chain(
                GFS_WIND_MIRRORS, WIND_ENRICHMENT_TIMEOUTS,
                variables=["ugrd10m", "vgrd10m", "tmp2m"],
                lat_range=lat_range,
                lon_range=lon_range,
                depth=None,
                label="Wind enrichment GFS",
                hours_back_options=(6,),
            )
        except Exception:
            return
        if not wind_json:
            return

        wind = _parse_erddap_to_grids(wind_json, ["ugrd10m", "vgrd10m", "tmp2m"])
        wind_lats = np.array(wind['lats'])
        wind_lons = np.array(wind['lons'])
        wlat_i = int(np.argmin(np.abs(wind_lats - latitude)))
        wlon_i = int(np.argmin(np.abs(wind_lons - lon_360)))
        wind_dts = [_parse_erddap_time(t) for t in wind['times']]
        u_series = wind['grids']['ugrd10m'][:, wlat_i, wlon_i]
        v_series = wind['grids']['vgrd10m'][:, wlat_i, wlon_i]
        t2_series = wind['grids']['tmp2m'][:, wlat_i, wlon_i]
        wind_secs = np.array([(w - wind_dts[0]).total_seconds() for w in wind_dts])

        filled = 0
        for entry in forecast:
            if entry.get('wind_speed') is not None and entry.get('wind_direction') is not None:
                continue
            try:
                edt = datetime.fromisoformat(entry['time'].replace('Z', '+00:00')).replace(tzinfo=None)
            except (KeyError, ValueError, AttributeError):
                continue
            t_sec = (edt - wind_dts[0]).total_seconds()
            # Interpolate GFS 3-hourly wind to the forecast hour
            if t_sec <= wind_secs[0]:
                u, v = float(u_series[0]), float(v_series[0])
            elif t_sec >= wind_secs[-1]:
                u, v = float(u_series[-1]), float(v_series[-1])
            else:
                idx = max(0, min(int(np.searchsorted(wind_secs, t_sec)) - 1, len(wind_secs) - 2))
                dt = wind_secs[idx + 1] - wind_secs[idx]
                w = (t_sec - wind_secs[idx]) / dt if dt > 0 else 0.0
                u = float(u_series[idx] * (1 - w) + u_series[idx + 1] * w)
                v = float(v_series[idx] * (1 - w) + v_series[idx + 1] * w)
            if math.isnan(u) or math.isnan(v):
                continue
            entry['wind_speed'] = round(math.sqrt(u * u + v * v) * 3.6, 1)  # m/s -> km/h
            entry['wind_direction'] = round((270 - math.degrees(math.atan2(v, u))) % 360, 1)
            filled += 1

        # Air temperature for the current row (tmp2m is Kelvin)
        if forecast and forecast[0].get('air_temperature') is None and len(t2_series):
            now_dt = datetime.now(timezone.utc).replace(tzinfo=None)
            ti = int(np.argmin(np.abs(np.array(
                [(w - now_dt).total_seconds() for w in wind_dts]))))
            t2 = float(t2_series[ti])
            if not math.isnan(t2):
                forecast[0]['air_temperature'] = round(t2 - 273.15, 1)

        logger.info(f"  ERDDAP wind fallback: filled {filled}/{len(forecast)} hours")
    except Exception as e:
        logger.warning(f"  ERDDAP wind fallback failed (non-critical): {e}")


def _trim_trailing_null_hours(forecast):
    """Drop the tail of hours with no wave height. Open-Meteo pads best_match
    to the requested horizon with nulls once its model runs out (MFWAM stops
    at day 10); a null tail would draw as a cliff to zero on the chart."""
    end = len(forecast)
    while end > 0 and forecast[end - 1].get("wave_height") is None:
        end -= 1
    return forecast[:end]


def _open_meteo_marine_hourly(latitude, longitude, model=None):
    """One Open-Meteo Marine call. Returns the parsed hourly dict or None.

    Fail fast: when Open-Meteo throttles Render's IP it answers with a quick
    4xx, but during upstream incidents it can also hang -- and an independent
    ERDDAP fallback is waiting, so don't burn the request budget on timeouts
    here (12s x 2 attempts max per call).
    """
    if model:
        # GFS-Wave has no peak-period field; its wave_period is the peak.
        fields = ("wave_height,wave_period,wave_direction,"
                  "wind_wave_height,wind_wave_period,wind_wave_direction")
    else:
        fields = ("wave_height,wave_peak_period,wave_period,wave_direction,"
                  "wind_wave_height,wind_wave_peak_period,wind_wave_period,"
                  "wind_wave_direction")
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": fields,
        "forecast_days": FORECAST_DAYS,
        "timezone": "UTC",
    }
    if model:
        params["models"] = model
    resp = _retry_request(lambda: requests.get(
        "https://marine-api.open-meteo.com/v1/marine",
        params=params,
        timeout=12,
    ), max_retries=1)
    if not resp.ok:
        logger.info(f"  Open-Meteo Marine ({model or 'best_match'}) HTTP {resp.status_code}")
        return None
    hourly = resp.json().get("hourly", {}) or {}
    times = hourly.get("time", [])
    wh = hourly.get("wave_height", []) or []
    present = [v for v in wh if v is not None]
    # A nearshore point can land on a land-masked grid cell: the model then
    # answers 0.0 at every hour instead of null (Waimea Bay, HI has done this
    # since 2026-11-02). Open ocean wave height is never flat zero for a full
    # forecast horizon, so an all-zero response is treated the same as no data.
    if not times or not present or not any(v > 0 for v in present):
        logger.info(f"  Open-Meteo Marine ({model or 'best_match'}) returned no wave data")
        return None
    return hourly


def _open_meteo_rows(hourly, latitude, longitude):
    """Turn one Open-Meteo Marine hourly block into forecast rows, with the
    null tail trimmed. Wind speed/direction are left as None (filled later by
    _enrich_with_wind)."""
    times = hourly.get("time", [])

    wh = hourly.get("wave_height", [])
    # Prefer peak period (Tp) to match NOMADS/WW3. best_match sometimes
    # returns null peak period for individual hours, so fall back to the
    # mean period array element-wise rather than letting the whole hour
    # go missing. GFS-Wave sends no peak arrays; its wave_period is Tp.
    wp_peak = hourly.get("wave_peak_period", []) or []
    wp_mean = hourly.get("wave_period", []) or []
    wd = hourly.get("wave_direction", []) or []
    wwh = hourly.get("wind_wave_height", []) or []
    wwp_peak = hourly.get("wind_wave_peak_period", []) or []
    wwp_mean = hourly.get("wind_wave_period", []) or []
    wwd = hourly.get("wind_wave_direction", []) or []

    # Compute sunrise/sunset for each unique date
    sunrise_map = {}
    sunset_map = {}
    for t_str in times:
        date_key = t_str[:10]  # "YYYY-MM-DD"
        if date_key not in sunrise_map:
            dt = datetime.strptime(date_key, "%Y-%m-%d")
            sr, ss = _sunrise_sunset(latitude, longitude, dt.date())
            sunrise_map[date_key] = sr
            sunset_map[date_key] = ss

    def _val(arr, idx):
        if idx < len(arr) and arr[idx] is not None:
            return round(float(arr[idx]), 2)
        return None

    def _period_val(peak_arr, mean_arr, idx):
        v = _val(peak_arr, idx)
        return v if v is not None else _val(mean_arr, idx)

    forecast = []
    for i, t_str in enumerate(times):
        date_key = t_str[:10]
        # Open-Meteo times are "YYYY-MM-DDTHH:MM" in UTC; append Z suffix
        time_str = t_str + "Z"
        forecast.append({
            "time": time_str,
            "wave_height": _val(wh, i),
            "wave_period": _period_val(wp_peak, wp_mean, i),
            "wave_direction": _val(wd, i),
            "wind_wave_height": _val(wwh, i),
            "wind_wave_period": _period_val(wwp_peak, wwp_mean, i),
            "wind_wave_direction": _val(wwd, i),
            "wind_speed": None,
            "wind_direction": None,
            "sunrise": sunrise_map.get(date_key),
            "sunset": sunset_map.get(date_key),
        })
    return _trim_trailing_null_hours(forecast)


def _get_point_from_open_meteo(latitude, longitude):
    """
    Fetches the point wave forecast from Open-Meteo Marine. best_match covers
    the hours it has (about days 1-10); GFS-Wave (OPEN_METEO_WAVE_MODEL)
    carries the rest of the FORECAST_DAYS horizon. Either model alone is the
    fallback when the other returns nothing. Returns (forecast list, source
    label) or (None, None). The label names the model behind the first hours,
    the ones the verification pipeline scores.
    """
    try:
        logger.info(f"Open-Meteo Marine point forecast for ({latitude}, {longitude})...")
        best = _open_meteo_marine_hourly(latitude, longitude)
        forecast = _open_meteo_rows(best, latitude, longitude) if best else []
        # The trim only drops a null tail, so an untrimmed block reached the
        # end of the requested horizon and GFS-Wave has nothing to add.
        covers_horizon = bool(forecast) and len(forecast) == len(best["time"])

        tail = []
        if not covers_horizon:
            gfs = _open_meteo_marine_hourly(latitude, longitude, model=OPEN_METEO_WAVE_MODEL)
            tail = _open_meteo_rows(gfs, latitude, longitude) if gfs else []

        if forecast:
            source = "Open-Meteo"
            last = forecast[-1]["time"]
            # ISO-8601 UTC strings of one format sort as times
            forecast = forecast + [row for row in tail if row["time"] > last]
        elif tail:
            source = "GFS-Wave"
            forecast = tail
        else:
            return None, None

        logger.info(f"  Open-Meteo Marine ({source}): {len(forecast)} hourly entries")
        return forecast, source

    except Exception as e:
        logger.error(f"Error fetching point forecast from Open-Meteo Marine: {e}")
        traceback.print_exc()
        return None, None


def _get_point_from_erddap(latitude, longitude):
    """
    Fetches wave and wind forecast for a single point using ERDDAP.
    WW3 for waves, GFS for wind, local computation for sunrise/sunset.

    Used as the fallback wave source when Open-Meteo Marine returns nothing
    (e.g. Render's shared egress IP is rate-limited). See get_point_weather_data.
    """
    try:
        # Convert longitude to 0-360 for ERDDAP
        lon_360 = longitude % 360

        # ±1° bounding box to find nearest ocean point (WW3 has land masking)
        lat_range = f"({latitude - 1}):({latitude + 1})"
        lon_range = f"({lon_360 - 1}):({lon_360 + 1})"

        # WW3 wave data, tried across two independent ERDDAP servers hosting
        # the same model. pae-paha (PacIOOS) is normally fast; upwell (the
        # CoastWatch mirror) is slower but answered when PacIOOS was pinned
        # at ~100s (2026-07-16 outage). This is the FINAL wave source in the
        # chain, so the mirror gets a generous timeout — with gunicorn's
        # request budget raised to match, a slow success still lands in the
        # cache even after Cloudflare cuts the client off at 100s, so the
        # user's retry is served instantly.
        # Wind fetch runs concurrently with the wave fetch below — the two
        # hit different datasets/servers and only meet at the interpolation
        # step. Sequentially this chain measured 198s during the 2026-07-16
        # outage; in parallel the slower leg dominates (~110s worst case).
        def _fetch_wind_json():
            wind_servers = [(host, dataset, budget) for (host, dataset), budget
                            in zip(GFS_WIND_MIRRORS, (30, 75))]
            for server, wind_dataset, server_timeout in wind_servers:
                for hours_back in [6, 12, 24]:
                    w_now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None) - timedelta(hours=hours_back)
                    w_start = w_now.isoformat() + "Z"
                    w_range = f"({w_start}):(last)"
                    try:
                        logger.info(f"Point forecast: fetching GFS wind from {server}, start={w_start}...")
                        return _fetch_erddap_grid(
                            server=server,
                            dataset=wind_dataset,
                            variables=["ugrd10m", "vgrd10m"],
                            time_range=w_range,
                            lat_range=lat_range,
                            lon_range=lon_range,
                            depth=None,
                            timeout=server_timeout
                        )
                    except requests.exceptions.HTTPError as e:
                        if e.response is not None and e.response.status_code == 404 and hours_back < 24:
                            logger.info(f"  ERDDAP 404 for wind with start {w_start}, retrying with older start...")
                            continue
                        code = e.response.status_code if e.response is not None else '?'
                        logger.warning(f"  GFS wind fetch from {server} failed: HTTP {code}")
                        break
                    except (requests.Timeout, requests.ConnectionError) as e:
                        logger.warning(f"  GFS wind fetch from {server} failed: {type(e).__name__}")
                        break
            return None

        from concurrent.futures import ThreadPoolExecutor
        wind_executor = ThreadPoolExecutor(max_workers=1)
        wind_future = wind_executor.submit(_fetch_wind_json)
        wind_executor.shutdown(wait=False)

        # upwell first: its data slices measured 32-69s during the 2026-07-16
        # incident (needs the 100s budget) while pae-paha's granule store was
        # pinned at ~100s or 503ing outright. On healthy days both answer in
        # a few seconds, so the ordering costs nothing.
        # Same mirrors as the grid endpoints, its own budgets: this is the
        # LAST wave source in the chain, so a slow success still beats no
        # forecast and it can afford to wait where the map cannot.
        wave_servers = [(host, dataset, budget) for (host, dataset), budget
                        in zip(WW3_WAVE_MIRRORS, (100, 45))]
        wave_json = None
        for server, dataset, server_timeout in wave_servers:
            # Retry with progressively older start times to handle ERDDAP
            # model update gaps
            for hours_back in [6, 12, 24]:
                now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None) - timedelta(hours=hours_back)
                t_start = now.isoformat() + "Z"
                time_range = f"({t_start}):(last)"
                try:
                    logger.info(f"Point forecast: fetching WW3 waves from {server} for ({latitude}, {longitude}), start={t_start}...")
                    wave_json = _fetch_erddap_grid(
                        server=server,
                        dataset=dataset,
                        variables=["Thgt", "Tper", "Tdir", "whgt", "wper"],
                        time_range=time_range,
                        lat_range=lat_range,
                        lon_range=lon_range,
                        depth=0,
                        timeout=server_timeout
                    )
                    break
                except requests.exceptions.HTTPError as e:
                    if e.response is not None and e.response.status_code == 404 and hours_back < 24:
                        logger.info(f"  ERDDAP 404 with start {t_start}, retrying with older start...")
                        continue
                    code = e.response.status_code if e.response is not None else '?'
                    logger.warning(f"  WW3 fetch from {server} failed: HTTP {code}")
                    break
                except (requests.Timeout, requests.ConnectionError) as e:
                    logger.warning(f"  WW3 fetch from {server} failed: {type(e).__name__}")
                    break
            if wave_json is not None:
                break
        if wave_json is None:
            logger.warning("All WW3 ERDDAP servers failed for point forecast")
            return None
        wave = _parse_erddap_to_grids(wave_json, ["Thgt", "Tper", "Tdir", "whgt", "wper"])

        # Find nearest non-NaN ocean grid point
        wave_lats = np.array(wave['lats'])
        wave_lons = np.array(wave['lons'])
        best_dist = float('inf')
        best_lat_i, best_lon_i = 0, 0
        for li, la in enumerate(wave_lats):
            for loi, lo in enumerate(wave_lons):
                if not np.isnan(wave['grids']['Thgt'][0, li, loi]):
                    lo_180 = lo - 360 if lo > 180 else lo
                    d = haversine_distance(latitude, longitude, la, lo_180)
                    if d < best_dist:
                        best_dist = d
                        best_lat_i, best_lon_i = li, loi
        logger.info(f"  Nearest ocean point: ({wave_lats[best_lat_i]}, {wave_lons[best_lon_i]}), distance: {best_dist:.1f} km")

        # Extract time series for the nearest ocean point
        wave_times = wave['times']
        wave_dts = [_parse_erddap_time(t) for t in wave_times]
        thgt = wave['grids']['Thgt'][:, best_lat_i, best_lon_i]
        tper = wave['grids']['Tper'][:, best_lat_i, best_lon_i]
        tdir = wave['grids']['Tdir'][:, best_lat_i, best_lon_i]
        whgt = wave['grids']['whgt'][:, best_lat_i, best_lon_i]
        wper = wave['grids']['wper'][:, best_lat_i, best_lon_i]

        # Collect the concurrently-fetched GFS wind (see _fetch_wind_json
        # above). Unlike waves, wind failure is survivable: the entries go
        # out with wind None and _enrich_in_parallel's wind backfill gets a
        # chance to fill them from Open-Meteo Weather.
        wind_json = wind_future.result()

        if wind_json is not None:
            wind = _parse_erddap_to_grids(wind_json, ["ugrd10m", "vgrd10m"])

            # Find nearest wind grid point
            wind_lats = np.array(wind['lats'])
            wind_lons = np.array(wind['lons'])
            wlat_i = int(np.argmin(np.abs(wind_lats - latitude)))
            wlon_i = int(np.argmin(np.abs(wind_lons - lon_360)))

            # Interpolate 3-hourly wind to hourly wave time steps
            wind_dts = [_parse_erddap_time(t) for t in wind['times']]
            wind_u = wind['grids']['ugrd10m'][:, wlat_i, wlon_i]
            wind_v = wind['grids']['vgrd10m'][:, wlat_i, wlon_i]

            wind_secs = np.array([(wdt - wind_dts[0]).total_seconds() for wdt in wind_dts])
            wind_speed_hourly = []
            wind_dir_hourly = []
            for wdt in wave_dts:
                t_sec = (wdt - wind_dts[0]).total_seconds()
                if t_sec <= wind_secs[0]:
                    u, v = float(wind_u[0]), float(wind_v[0])
                elif t_sec >= wind_secs[-1]:
                    u, v = float(wind_u[-1]), float(wind_v[-1])
                else:
                    idx = max(0, min(int(np.searchsorted(wind_secs, t_sec)) - 1, len(wind_secs) - 2))
                    dt = wind_secs[idx + 1] - wind_secs[idx]
                    w = (t_sec - wind_secs[idx]) / dt if dt > 0 else 0.0
                    u = float(wind_u[idx] * (1 - w) + wind_u[idx + 1] * w)
                    v = float(wind_v[idx] * (1 - w) + wind_v[idx + 1] * w)
                speed = math.sqrt(u**2 + v**2) * 3.6  # m/s to km/h
                direction = (270 - math.degrees(math.atan2(v, u))) % 360
                wind_speed_hourly.append(round(speed, 1))
                wind_dir_hourly.append(round(direction, 1))
        else:
            logger.warning("All GFS wind ERDDAP servers failed — leaving wind for enrichment backfill")
            wind_speed_hourly = [None] * len(wave_dts)
            wind_dir_hourly = [None] * len(wave_dts)

        # Compute sunrise/sunset for each day in forecast
        sunrise_map = {}
        sunset_map = {}
        for wdt in wave_dts:
            date_key = wdt.strftime('%Y-%m-%d')
            if date_key not in sunrise_map:
                sr, ss = _sunrise_sunset(latitude, longitude, wdt.date())
                sunrise_map[date_key] = sr
                sunset_map[date_key] = ss

        # Build output in same format frontend expects
        forecast = []
        for i, wdt in enumerate(wave_dts):
            date_key = wdt.strftime('%Y-%m-%d')
            forecast.append({
                "time": wdt.strftime('%Y-%m-%dT%H:%M') + 'Z',
                "wave_height": float(thgt[i]) if not np.isnan(thgt[i]) else None,
                "wave_period": float(tper[i]) if not np.isnan(tper[i]) else None,
                "wave_direction": float(tdir[i]) if not np.isnan(tdir[i]) else None,
                "wind_wave_height": float(whgt[i]) if not np.isnan(whgt[i]) else None,
                "wind_wave_period": float(wper[i]) if not np.isnan(wper[i]) else None,
                "wind_speed": wind_speed_hourly[i],
                "wind_direction": wind_dir_hourly[i],
                "sunrise": sunrise_map.get(date_key),
                "sunset": sunset_map.get(date_key),
            })

        return forecast

    except Exception as e:
        logger.error(f"Error fetching point forecast from ERDDAP: {e}")
        traceback.print_exc()
        return None

class ErddapRedirect(requests.ConnectionError):
    """The host 302'd a griddap DATA query — it no longer serves data itself.

    On 2026-08-25 upwell and coastwatch.pfeg became redirect shims pointing
    every data query at pae-paha.pacioos.hawaii.edu, while still serving
    dataset PAGES locally — so metadata probes said "healthy" while every
    real query landed on the one sick box. requests follows redirects
    silently by default, which made the mirror chain PacIOOS twice and spent
    both budgets proving one server sick. Subclasses ConnectionError
    DELIBERATELY: the chain and the point-forecast bypass loops already
    treat ConnectionError as "host dead, move on", so the pinned
    404-walk-vs-timeout semantics hold without touching them.
    """

    def __init__(self, server, location):
        self.server = server
        self.location = location
        super().__init__(f"{server} redirected the data query to {location}")


class ErddapCircuitOpen(requests.ConnectionError):
    """The breaker is open for this host; the call failed without a socket."""

    def __init__(self, server, retry_at):
        self.server = server
        self.retry_at = retry_at
        super().__init__(f"circuit open for {server} until {retry_at:.0f}")


def _get_json_with_deadline(url, deadline_s):
    """GET with a WALL-CLOCK bound, redirects never followed.

    requests' read timeout is between-bytes, not end-to-end: a server
    drip-feeding at 120 KB/s never trips it. That is how the basin fetch ran
    177s against a nominal 70s "budget" on 2026-08-25 and held request
    threads long enough to 502 the whole site. Every budget in this file is
    decorative without this function.
    """
    start = time.monotonic()
    response = requests.get(url, timeout=min(deadline_s, 30),
                            allow_redirects=False, stream=True)
    try:
        if not (300 <= response.status_code < 400):
            chunks = []
            for chunk in response.iter_content(chunk_size=65536):
                if time.monotonic() - start > deadline_s:
                    raise requests.Timeout(
                        f"wall-clock deadline of {deadline_s}s exceeded")
                chunks.append(chunk)
            response._content = b"".join(chunks)
        return response
    finally:
        response.close()


# Circuit breaker, keyed by host. It protects THREAD TIME, not data
# availability: with 1 worker x 8 threads, eight requests waiting out a sick
# server is a site outage, so once a host has proven slow-dead we fail the
# next calls in microseconds instead of re-proving it at full budget.
#
# 404s and 500s count as the host ANSWERING — the chain's walk-the-clock-back
# behaviour on 404 must keep working, and a host that answers quickly is not
# costing threads. Only Timeout / ConnectionError / a redirect-shim response
# count against the host.
ERDDAP_BREAKER_THRESHOLD = 3
ERDDAP_BREAKER_COOLDOWN_S = 600
_erddap_breakers = {}
_erddap_breaker_lock = threading.Lock()
# Background workers set .active = True: they bypass the preflight (their
# generous budgets are the only calls that can SUCCEED against a server that
# needs 130s+, so they must not be locked out) but still record outcomes —
# a warmer success is what closes the breaker. Without this, short-budget
# request probes would claim the half-open slot, fail, and re-open forever.
_BREAKER_EXEMPT = threading.local()


class _breaker_exempt:
    def __enter__(self):
        _BREAKER_EXEMPT.active = True
        return self

    def __exit__(self, *exc):
        _BREAKER_EXEMPT.active = False
        return False


def _breaker_preflight(server):
    """Raise ErddapCircuitOpen when the host's breaker is open.

    Returns True when this call has claimed the single half-open probe slot
    (the caller's outcome then decides close vs re-open).
    """
    now = time.monotonic()
    with _erddap_breaker_lock:
        b = _erddap_breakers.get(server)
        if b is None or b.get('opened_at') is None:
            return False
        elapsed = now - b['opened_at']
        if elapsed < ERDDAP_BREAKER_COOLDOWN_S:
            raise ErddapCircuitOpen(server, b['opened_at'] + ERDDAP_BREAKER_COOLDOWN_S)
        if b.get('probe_inflight'):
            raise ErddapCircuitOpen(server, now + 30)
        b['probe_inflight'] = True
        return True


def _breaker_record(server, ok, probe=False):
    with _erddap_breaker_lock:
        b = _erddap_breakers.setdefault(
            server, {'failures': 0, 'opened_at': None, 'probe_inflight': False})
        if probe:
            b['probe_inflight'] = False
        if ok:
            b['failures'] = 0
            b['opened_at'] = None
        else:
            b['failures'] += 1
            if b['opened_at'] is not None or b['failures'] >= ERDDAP_BREAKER_THRESHOLD:
                b['opened_at'] = time.monotonic()
                b['failures'] = ERDDAP_BREAKER_THRESHOLD


def _breaker_snapshot():
    """Live breaker states for /api/health-upstreams."""
    now = time.monotonic()
    out = {}
    with _erddap_breaker_lock:
        for server, b in _erddap_breakers.items():
            if b.get('opened_at') is not None:
                remaining = ERDDAP_BREAKER_COOLDOWN_S - (now - b['opened_at'])
                state = 'open' if remaining > 0 else 'half-open'
                out[server] = {'state': state,
                               'retry_in_s': max(0, round(remaining))}
            else:
                out[server] = {'state': 'closed', 'failures': b['failures']}
    return out


def _fetch_erddap_grid(server, dataset, variables, time_range, lat_range, lon_range, depth=None, timeout=30):
    """
    Fetch gridded data from an ERDDAP griddap server in JSON format.
    Returns the parsed JSON response containing a table of rows.

    timeout is a WALL-CLOCK deadline (see _get_json_with_deadline), the call
    is breaker-gated per host, and redirects are never followed — a 302 on a
    data query means this host is a shim for another server, which must be
    treated as "this mirror is gone", not silently obeyed.
    """
    var_parts = []
    for var in variables:
        dims = f"[{time_range}]"
        if depth is not None:
            dims += f"[({depth})]"
        dims += f"[{lat_range}]"
        dims += f"[{lon_range}]"
        var_parts.append(f"{var}{dims}")

    query = ",".join(var_parts)
    url = f"https://{server}/erddap/griddap/{dataset}.json?{query}"
    logger.info(f"  ERDDAP request: {url[:150]}...")

    exempt = getattr(_BREAKER_EXEMPT, 'active', False)
    probe = False if exempt else _breaker_preflight(server)
    try:
        response = _get_json_with_deadline(url, timeout)
    except (requests.Timeout, requests.ConnectionError):
        _breaker_record(server, ok=False, probe=probe)
        raise
    if 300 <= response.status_code < 400:
        location = response.headers.get('Location', '(no Location header)')
        logger.warning(f"  {server} redirected the data query to {location} — "
                       f"treating this mirror as gone")
        _breaker_record(server, ok=False, probe=probe)
        raise ErddapRedirect(server, location)
    # Any completed HTTP response — 200, 404, 500 — means the host answered
    # fast. 404 must not open the breaker or the chain's clock-walk dies.
    _breaker_record(server, ok=True, probe=probe)
    response.raise_for_status()
    return response.json()


# One entry each, and that is the truth. Until 2026-08-25 these listed
# upwell/coastwatch first as "mirrors" of PacIOOS — then NOAA consolidated
# the West Coast ERDDAP family into redirect shims, and every data query on
# every listed host landed on pae-paha anyway. Keeping the shims listed
# doubled the worst case (two budgets spent proving one sick server sick)
# and lied to the breaker (two "hosts" that are one box). The redirect guard
# in _fetch_erddap_grid is what turns any future consolidation into a loud
# ErddapRedirect instead of a silent slowdown.
#
# These live at module scope because the point forecast and both grid
# endpoints all draw from them; delisting or adding a host is one edit.
WW3_WAVE_MIRRORS = [
    ("pae-paha.pacioos.hawaii.edu", "ww3_global"),
]
GFS_WIND_MIRRORS = [
    ("pae-paha.pacioos.hawaii.edu", "ncep_global"),
]


def _fetch_erddap_grid_chain(mirrors, timeouts, variables, lat_range, lon_range,
                             depth, label, time_stride=None,
                             hours_back_options=(6, 12, 24)):
    """Fetch a grid from the first mirror in `mirrors` that answers.

    `timeouts` runs parallel to `mirrors` and gives each host its own budget,
    because the fallback is usually the slower box and a budget tight enough
    for the healthy one would reject it on arrival.

    Two different failures are being handled here and they need opposite
    responses. A 404 means this host is fine but has not published the hour we
    asked for yet, so we walk the start time backwards on the SAME host. A
    timeout or a connection error means the host itself is no good, so we stop
    walking and move to the next one -- retrying an older start against a box
    that is not answering just spends the whole request budget proving it three
    times.

    Raises the last error if every mirror failed, so the caller sees a real
    exception rather than a None it has to re-interpret.
    """
    last_error = None
    for (server, dataset), timeout in zip(mirrors, timeouts):
        for hours_back in hours_back_options:
            now = datetime.now(timezone.utc).replace(
                minute=0, second=0, microsecond=0, tzinfo=None) - timedelta(hours=hours_back)
            t_start = now.isoformat() + "Z"
            time_range = (f"({t_start}):{time_stride}:(last)" if time_stride
                          else f"({t_start}):(last)")
            try:
                logger.info(f"{label}: fetching from {server}/{dataset}, start={t_start}...")
                return _fetch_erddap_grid(
                    server=server,
                    dataset=dataset,
                    variables=variables,
                    time_range=time_range,
                    lat_range=lat_range,
                    lon_range=lon_range,
                    depth=depth,
                    timeout=timeout,
                )
            except requests.exceptions.HTTPError as e:
                last_error = e
                code = e.response.status_code if e.response is not None else None
                if code == 404:
                    logger.info(f"  404 with start {t_start}, trying an older start...")
                    continue
                logger.warning(f"  {label} from {server} failed: HTTP {code or '?'}")
                break
            except (requests.Timeout, requests.ConnectionError) as e:
                last_error = e
                logger.warning(f"  {label} from {server} failed: {type(e).__name__}")
                break
    logger.warning(f"{label}: every mirror failed")
    if last_error is not None:
        raise last_error
    return None


def _parse_erddap_to_grids(erddap_json, variable_names):
    """
    Parse ERDDAP JSON table response into structured numpy grid arrays.
    Returns dict with 'times', 'lats', 'lons', and 'grids' (variable name → 3D numpy array).
    """
    table = erddap_json['table']
    col_names = table['columnNames']
    rows = table['rows']

    time_col = col_names.index('time')
    lat_col = col_names.index('latitude')
    lon_col = col_names.index('longitude')
    var_cols = {var: col_names.index(var) for var in variable_names}

    # Extract unique sorted dimension values
    times = sorted(set(row[time_col] for row in rows))
    lats = sorted(set(row[lat_col] for row in rows))
    lons = sorted(set(row[lon_col] for row in rows))

    time_idx = {t: i for i, t in enumerate(times)}
    lat_idx = {la: i for i, la in enumerate(lats)}
    lon_idx = {lo: i for i, lo in enumerate(lons)}

    grids = {}
    for var in variable_names:
        grids[var] = np.full((len(times), len(lats), len(lons)), np.nan)

    for row in rows:
        ti = time_idx[row[time_col]]
        lai = lat_idx[row[lat_col]]
        loi = lon_idx[row[lon_col]]
        for var in variable_names:
            val = row[var_cols[var]]
            if val is not None:
                grids[var][ti, lai, loi] = val

    return {'times': times, 'lats': lats, 'lons': lons, 'grids': grids}

# Display precision for the five gridded fields. These grids serialize straight
# to JSON and are the largest responses the app produces, so precision here is a
# bandwidth decision as much as a numeric one: an unrounded float64 spends 17-18
# characters saying "357.334826224105" for a wind direction that is drawn as an
# arrow rotated to the nearest degree.
#
# The two wind fields were two-thirds of the 19.6 MB ocean-basin payload for
# exactly that reason. They are COMPUTED rather than copied -- the sqrt and
# arctan2 in _interpolate_wind_to_hourly produce full-width doubles, where the
# wave fields inherit ERDDAP's already-short float32 text and cost a quarter as
# much per value. Nothing was wrong with the numbers; they were just written out
# at a precision no consumer asked for.
#
# Every tolerance below sits under what the renderer can express: the field
# rasters quantize through a seven-stop ramp into 8-bit RGB, arrows are drawn
# about 1.4px wide, and the readouts apply toFixed(1) to height, toFixed(0) to
# period and Math.round to wind speed. Measured effect on the basin payload:
# 6.54 MB to 1.68 MB on the wire, 17.5 MB to 6.6 MB parsed.
# The basin's time cadence. It is global and 52x120 wide, so every extra frame
# costs real bytes across the whole ocean, and nothing about a basin-scale swell
# field changes meaningfully inside three hours.
#
# The LOCAL grid is deliberately NOT strided -- see _get_grid_from_erddap. The
# two axes differing is fine and intended: the client resolves frames by
# timestamp, not by index, so it does not need them to agree. It used to need
# that, which is how a real bug hid here for weeks.
GRID_TIME_STRIDE = 3

GRID_ROUNDING = {
    'wave_height': 2,      # 1 cm -- displayed in feet, where 0.01 m is 0.03 ft
    'wave_period': 1,      # 0.1 s -- displayed as whole seconds
    'wave_direction': 0,   # 1 degree -- drawn as a rotated arrow
    'wind_speed': 1,       # 0.1 unit -- displayed as an integer
    'wind_direction': 0,   # 1 degree -- drawn as a rotated arrow
    # primary swell partition, served opt-in via ?fields=swell
    'swell_height': 2,
    'swell_period': 1,
    'swell_direction': 0,
}


def _round_grid(arr, decimals):
    """Round one gridded field for JSON output; whole numbers when decimals is 0.

    np.round runs over the array in C, so this is cheaper than what it replaces:
    json.dumps was paying per-element Python cost to emit the longer reprs.
    """
    if decimals == 0:
        return np.round(arr).astype(int).tolist()
    return np.round(arr, decimals).tolist()


def _grid_fields(wave_height, wave_period, wave_direction, wind_speed, wind_direction):
    """The five gridded fields at display precision, ready to go into a response.

    Shared by all three grid producers (NOMADS and ERDDAP local grids, and the
    global basin) so the precision contract lives in one place. tests/
    test_grid_precision.py pins it -- a future refactor that reaches for a bare
    .tolist() again would otherwise silently restore several megabytes and break
    no test.
    """
    values = {
        'wave_height': wave_height, 'wave_period': wave_period,
        'wave_direction': wave_direction, 'wind_speed': wind_speed,
        'wind_direction': wind_direction,
    }
    return {name: _round_grid(arr, GRID_ROUNDING[name]) for name, arr in values.items()}


def _parse_erddap_time(t):
    """Parse ERDDAP timestamp (may or may not have trailing Z, fractional seconds, etc.)."""
    for fmt in ('%Y-%m-%dT%H:%M:%SZ', '%Y-%m-%dT%H:%M:%S.%fZ', '%Y-%m-%dT%H:%M:%S'):
        try:
            return datetime.strptime(t, fmt)
        except ValueError:
            continue
    return datetime.fromisoformat(t.replace('Z', '+00:00').replace('+00:00', ''))

def _sunrise_sunset(lat, lon, date):
    """
    Compute sunrise and sunset times using NOAA solar equations.
    Returns (sunrise_iso, sunset_iso) strings in 'YYYY-MM-DDTHH:MM' format (UTC).
    Returns (None, None) for polar day/night.
    """
    n = date.timetuple().tm_yday
    gamma = 2 * math.pi / 365 * (n - 1)

    # Equation of time (minutes)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(gamma)
             - 0.032077 * math.sin(gamma)
             - 0.014615 * math.cos(2 * gamma)
             - 0.040849 * math.sin(2 * gamma))

    # Solar declination (radians)
    decl = (0.006918 - 0.399912 * math.cos(gamma) + 0.070257 * math.sin(gamma)
            - 0.006758 * math.cos(2 * gamma) + 0.000907 * math.sin(2 * gamma)
            - 0.002697 * math.cos(3 * gamma) + 0.00148 * math.sin(3 * gamma))

    lat_rad = math.radians(lat)

    # Hour angle
    cos_ha = (math.cos(math.radians(90.833)) / (math.cos(lat_rad) * math.cos(decl))
              - math.tan(lat_rad) * math.tan(decl))

    if cos_ha > 1 or cos_ha < -1:
        return None, None  # Polar night or day

    ha = math.degrees(math.acos(cos_ha))

    # Sunrise and sunset in minutes from midnight UTC
    sunrise_min = 720 - 4 * (lon + ha) - eqtime
    sunset_min = 720 - 4 * (lon - ha) - eqtime

    def min_to_iso(minutes):
        # minutes can fall outside [0, 1440] when the local sunrise/sunset
        # is on a different UTC date than `date`. E.g., for US East Coast in
        # May, sunset at ~20:00 EDT lands at ~00:07 UTC the next day, giving
        # minutes >= 1440. Carry the overflow into the date instead of
        # modding it away, which previously placed sunset on the prior day.
        day_offset, minutes_in_day = divmod(minutes, 1440)
        actual_date = date + timedelta(days=int(day_offset))
        h = int(minutes_in_day // 60)
        m = int(minutes_in_day % 60)
        return f"{actual_date.isoformat()}T{h:02d}:{m:02d}Z"

    return min_to_iso(sunrise_min), min_to_iso(sunset_min)

def _interpolate_wind_to_hourly(wind_parsed, target_times_dt, target_lats, target_lons_360):
    """
    Interpolate 3-hourly GFS U/V wind data to hourly time steps.
    Returns (wind_speed_grid, wind_dir_grid) as numpy arrays.
    Wind speed in km/h, direction in meteorological degrees.
    """
    num_times = len(target_times_dt)
    num_lats = len(target_lats)
    num_lons = len(target_lons_360)

    wind_speed_out = np.zeros((num_times, num_lats, num_lons))
    wind_dir_out = np.zeros((num_times, num_lats, num_lons))

    if not wind_parsed or not wind_parsed['times']:
        return wind_speed_out, wind_dir_out

    wind_dts = [_parse_erddap_time(t) for t in wind_parsed['times']]
    wind_u = wind_parsed['grids']['ugrd10m']
    wind_v = wind_parsed['grids']['vgrd10m']

    # Spatially align wind grid to target grid if needed
    if len(wind_parsed['lats']) == num_lats and len(wind_parsed['lons']) == num_lons:
        u_aligned = wind_u
        v_aligned = wind_v
    else:
        wind_lats_arr = np.array(wind_parsed['lats'])
        wind_lons_arr = np.array(wind_parsed['lons'])
        nn_lat = np.array([np.argmin(np.abs(wind_lats_arr - la)) for la in target_lats])
        nn_lon = np.array([np.argmin(np.abs(wind_lons_arr - lo)) for lo in target_lons_360])
        lat_mesh, lon_mesh = np.meshgrid(nn_lat, nn_lon, indexing='ij')
        u_aligned = np.array([wind_u[t][lat_mesh, lon_mesh] for t in range(len(wind_dts))])
        v_aligned = np.array([wind_v[t][lat_mesh, lon_mesh] for t in range(len(wind_dts))])

    # Linearly interpolate 3-hourly U/V to each hourly time step
    wind_secs = np.array([(wdt - wind_dts[0]).total_seconds() for wdt in wind_dts])
    for ti, tdt in enumerate(target_times_dt):
        t_sec = (tdt - wind_dts[0]).total_seconds()
        if t_sec <= wind_secs[0]:
            u_interp, v_interp = u_aligned[0], v_aligned[0]
        elif t_sec >= wind_secs[-1]:
            u_interp, v_interp = u_aligned[-1], v_aligned[-1]
        else:
            idx = max(0, min(int(np.searchsorted(wind_secs, t_sec)) - 1, len(wind_secs) - 2))
            dt = wind_secs[idx + 1] - wind_secs[idx]
            w = (t_sec - wind_secs[idx]) / dt if dt > 0 else 0.0
            u_interp = u_aligned[idx] * (1 - w) + u_aligned[idx + 1] * w
            v_interp = v_aligned[idx] * (1 - w) + v_aligned[idx + 1] * w

        wind_speed_out[ti] = np.sqrt(u_interp**2 + v_interp**2) * 3.6  # m/s → km/h
        wind_dir_out[ti] = (270 - np.degrees(np.arctan2(v_interp, u_interp))) % 360

    return wind_speed_out, wind_dir_out

# ---------------------------------------------------------------------------
# GFS-Wave Atlantic 0.16° via NOMADS OPeNDAP
# ---------------------------------------------------------------------------
NOMADS_BASE = "https://nomads.ncep.noaa.gov/dods/wave/gfswave"
GFSWAVE_ATL_LAT_MIN = 0.0
GFSWAVE_ATL_LAT_MAX = 55.0
GFSWAVE_ATL_LON_MIN = 260.0   # -100°W in 0-360
GFSWAVE_ATL_LON_MAX = 310.0   # -50°W in 0-360
GFSWAVE_ATL_RES = 1.0 / 6.0   # 0.16667°
NOMADS_CYCLE_CACHE_TTL = 1800  # 30 min

def _in_gfswave_atlantic_coverage(lat, lon):
    """Return True if lat/lon is inside the GFS-Wave Atlantic 0.16deg domain."""
    lon_360 = lon % 360
    return (GFSWAVE_ATL_LAT_MIN <= lat <= GFSWAVE_ATL_LAT_MAX and
            GFSWAVE_ATL_LON_MIN <= lon_360 <= GFSWAVE_ATL_LON_MAX)

def _nomads_lat_index(lat):
    """Convert latitude to 0-based grid index in GFS-Wave Atlantic."""
    return round((lat - GFSWAVE_ATL_LAT_MIN) / GFSWAVE_ATL_RES)

def _nomads_lon_index(lon_360):
    """Convert longitude (0-360) to 0-based grid index in GFS-Wave Atlantic."""
    return round((lon_360 - GFSWAVE_ATL_LON_MIN) / GFSWAVE_ATL_RES)

def _find_latest_nomads_cycle():
    """
    Find the latest available NOMADS GFS-Wave Atlantic cycle URL.
    Tries today's cycles (newest first), then yesterday's.
    Result is cached for 30 minutes.
    """
    # NOMADS retired its OpenDAP/DODS service entirely (NWS Service Change
    # Notice 25-81; observed 2026-07-16 — every dods URL now redirects to an
    # "OpenDAP format has been retired" page). Short-circuit until the
    # fetchers are ported to the grib-filter or NODD S3 interfaces; the rest
    # of the NOMADS machinery below is kept for that port.
    return None

    cache_key = "nomads_cycle"
    now_ts = time.time()
    if cache_key in _cache and now_ts - _cache[cache_key]['time'] < NOMADS_CYCLE_CACHE_TTL:
        return _cache[cache_key]['data']

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    yesterday = now - timedelta(days=1)

    for day in [now, yesterday]:
        date_str = day.strftime('%Y%m%d')
        for cycle in ['18', '12', '06', '00']:
            # Skip obviously future cycles
            if day.date() == now.date() and int(cycle) > now.hour:
                continue
            url = f"{NOMADS_BASE}/{date_str}/gfswave.atlocn.0p16_{cycle}z"
            try:
                # 4s probe: when NOMADS is down-but-slow, every cycle probe
                # times out — at 10s that's up to 80s before the failure is
                # cached. Healthy NOMADS answers these in well under a second.
                test_url = f"{url}.ascii?time[0:0]"
                resp = requests.get(test_url, timeout=4)
                if resp.status_code == 200 and resp.headers.get('content-type', '').startswith('text/plain'):
                    logger.info(f"NOMADS cycle found: {date_str}/{cycle}z")
                    # Through _cache_store, not a bare assignment: a direct
                    # write skips the byte accounting and leaves _cache_bytes
                    # drifting from reality. Unreachable today (see the
                    # short-circuit above) but this is exactly the kind of
                    # detail a port would not think to check.
                    with _cache_lock:
                        _cache_store(cache_key, url, _deep_size(url))
                    return url
            except Exception:
                continue

    logger.info("No NOMADS cycle available")
    # Cache the failure for 5 minutes to avoid hammering NOMADS when it's down.
    # _cache_store stamps time.time(), so the backdating that shortened this
    # TTL has to be reapplied after the insert rather than passed in.
    with _cache_lock:
        _cache_store(cache_key, None, 0)
        _cache[cache_key]['time'] = now_ts - (NOMADS_CYCLE_CACHE_TTL - 300)
    return None

def _fetch_nomads_opendap(base_url, variables, time_slice, lat_slice, lon_slice):
    """
    Fetch data from NOMADS OPeNDAP ASCII interface.
    Slices use OPeNDAP syntax: "[start:stride:end]" (0-based, inclusive).
    Returns parsed dict with 'times', 'lats', 'lons', 'grids'.
    """
    parts = [f"{var}{time_slice}{lat_slice}{lon_slice}" for var in variables]
    constraint = ",".join(parts)
    url = f"{base_url}.ascii?{constraint}"
    logger.info(f"  NOMADS request: {url[:180]}...")

    # NOMADS ASCII slices can be slow but 120s pinned gunicorn threads for
    # two minutes per hung request; 45s still passes normal grid fetches and
    # the Open-Meteo fallback covers the rest.
    resp = requests.get(url, timeout=45)
    resp.raise_for_status()
    return _parse_opendap_ascii(resp.text, variables)

def _parse_opendap_ascii(text, variable_names):
    """
    Parse NOMADS OPeNDAP ASCII response into structured numpy grids.
    Returns dict with 'times' (list of datetime), 'lats', 'lons',
    and 'grids' (variable name -> 3D numpy array [time, lat, lon]).

    NOMADS ASCII format (no separator, dimensions repeat per variable):
        htsgwsfc, [2][3][3]
        [0][0], 9.999E20, 0.88, 1.05
        ...
        time, [2]
        739668.5, 739668.625
        lat, [3]
        34.333, 34.500, 34.667
        lon, [3]
        282.333, 282.500, 282.667
        perpwsfc, [2][3][3]
        ...
    """
    lines = text.strip().split('\n')

    raw_grids = {}
    dims = {}
    current_type = None   # 'var' or 'dim'
    current_name = None
    current_data = []
    var_set = set(variable_names)
    dim_names = {'time', 'lat', 'lon', 'latitude', 'longitude'}

    def _save():
        """Save accumulated data for the current section."""
        if current_name is None or not current_data:
            return
        if current_type == 'var':
            raw_grids[current_name] = current_data
        elif current_type == 'dim':
            dim_key = current_name.replace('latitude', 'lat').replace('longitude', 'lon')
            dims[dim_key] = current_data

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        comma_pos = stripped.find(',')
        if comma_pos > 0:
            name_part = stripped[:comma_pos].strip()
            rest = stripped[comma_pos + 1:].strip()

            # Variable header: "htsgwsfc, [2][3][3]" — multiple bracket groups
            if name_part in var_set and rest.startswith('[') and '][' in rest:
                _save()
                current_type = 'var'
                current_name = name_part
                current_data = []
                continue

            # Dimension header: "time, [2]" — single bracket group like [N]
            if name_part in dim_names and rest.startswith('[') and rest.endswith(']') and rest[1:-1].isdigit():
                _save()
                current_type = 'dim'
                current_name = name_part
                current_data = []
                continue

        # Data lines
        if current_type == 'var':
            # "[t][lat], val, val, val, ..."
            bracket_end = stripped.rfind(']')
            if bracket_end >= 0:
                vals_str = stripped[bracket_end + 1:].lstrip(',').strip()
            else:
                vals_str = stripped
            if vals_str:
                for v in vals_str.split(','):
                    v = v.strip()
                    if v:
                        current_data.append(float(v))
        elif current_type == 'dim':
            for v in stripped.rstrip(',').split(','):
                v = v.strip()
                if v:
                    current_data.append(float(v))

    _save()  # Save final section

    times_raw = dims.get('time', [])
    lats = dims.get('lat', [])
    lons = dims.get('lon', [])
    nt, nla, nlo = len(times_raw), len(lats), len(lons)
    expected = nt * nla * nlo

    # Convert NOMADS time (days since 0001-01-01 proleptic Gregorian) to datetime
    time_dts = []
    for t in times_raw:
        ordinal = int(t)
        frac = t - ordinal
        time_dts.append(datetime.fromordinal(ordinal) + timedelta(seconds=round(frac * 86400)))

    # Reshape variable data into 3D grids
    result_grids = {}
    for var in variable_names:
        if var in raw_grids and len(raw_grids[var]) == expected:
            arr = np.array(raw_grids[var])
            arr[arr > 9.99e20] = np.nan  # Replace fill values
            result_grids[var] = arr.reshape((nt, nla, nlo))
        else:
            if var in raw_grids:
                logger.warning(f"  Warning: {var} has {len(raw_grids[var])} values, expected {expected}")
            result_grids[var] = np.full((nt, nla, nlo), np.nan)

    return {'times': time_dts, 'lats': lats, 'lons': lons, 'grids': result_grids}

def _get_point_from_nomads(lat, lon):
    """
    Fetch point forecast from NOMADS GFS-Wave Atlantic 0.16deg.
    Returns forecast list in the same format as _get_point_from_open_meteo.
    """
    base_url = _find_latest_nomads_cycle()
    if not base_url:
        return None

    lon_360 = lon % 360

    # +/-1 degree bounding box in grid indices
    lat_lo = max(0, _nomads_lat_index(lat - 1))
    lat_hi = _nomads_lat_index(min(lat + 1, GFSWAVE_ATL_LAT_MAX))
    lon_lo = max(0, _nomads_lon_index(max(lon_360 - 1, GFSWAVE_ATL_LON_MIN)))
    lon_hi = _nomads_lon_index(min(lon_360 + 1, GFSWAVE_ATL_LON_MAX))

    # First 56 time steps = 7 days at 3-hourly
    time_slice = "[0:1:55]"
    lat_slice = f"[{lat_lo}:1:{lat_hi}]"
    lon_slice = f"[{lon_lo}:1:{lon_hi}]"

    variables = ["htsgwsfc", "perpwsfc", "dirpwsfc", "wvhgtsfc", "wvpersfc"]

    logger.info(f"Point forecast: fetching NOMADS GFS-Wave for ({lat}, {lon})...")
    data = _fetch_nomads_opendap(base_url, variables, time_slice, lat_slice, lon_slice)

    # Find nearest non-NaN ocean grid point
    lats_arr = np.array(data['lats'])
    lons_arr = np.array(data['lons'])
    best_dist = float('inf')
    best_li, best_loi = 0, 0
    for li, la in enumerate(lats_arr):
        for loi, lo in enumerate(lons_arr):
            if not np.isnan(data['grids']['htsgwsfc'][0, li, loi]):
                lo_180 = lo - 360 if lo > 180 else lo
                d = haversine_distance(lat, lon, la, lo_180)
                if d < best_dist:
                    best_dist = d
                    best_li, best_loi = li, loi

    if best_dist == float('inf'):
        logger.info("  No ocean grid points found in NOMADS data")
        return None

    logger.info(f"  Nearest ocean point: ({lats_arr[best_li]:.2f}, {lons_arr[best_loi]:.2f}), distance: {best_dist:.1f} km")

    # Extract time series at nearest point
    time_dts = data['times']
    htsgw = data['grids']['htsgwsfc'][:, best_li, best_loi]
    perpw = data['grids']['perpwsfc'][:, best_li, best_loi]
    dirpw = data['grids']['dirpwsfc'][:, best_li, best_loi]
    wvhgt = data['grids']['wvhgtsfc'][:, best_li, best_loi]
    wvper = data['grids']['wvpersfc'][:, best_li, best_loi]

    # Interpolate 3-hourly to hourly
    src_secs = np.array([(t - time_dts[0]).total_seconds() for t in time_dts])
    hourly_dts = []
    dt = time_dts[0]
    while dt <= time_dts[-1]:
        hourly_dts.append(dt)
        dt += timedelta(hours=1)
    tgt_secs = np.array([(t - time_dts[0]).total_seconds() for t in hourly_dts])

    htsgw_h = np.interp(tgt_secs, src_secs, htsgw)
    perpw_h = np.interp(tgt_secs, src_secs, perpw)
    # Circular interpolation for direction (handles 0/360 wrap)
    sin_dir = np.interp(tgt_secs, src_secs, np.sin(np.radians(dirpw)))
    cos_dir = np.interp(tgt_secs, src_secs, np.cos(np.radians(dirpw)))
    dirpw_h = np.degrees(np.arctan2(sin_dir, cos_dir)) % 360
    wvhgt_h = np.interp(tgt_secs, src_secs, wvhgt)
    wvper_h = np.interp(tgt_secs, src_secs, wvper)

    # Compute sunrise/sunset for each day
    sunrise_map = {}
    sunset_map = {}
    for wdt in hourly_dts:
        date_key = wdt.strftime('%Y-%m-%d')
        if date_key not in sunrise_map:
            sr, ss = _sunrise_sunset(lat, lon, wdt.date())
            sunrise_map[date_key] = sr
            sunset_map[date_key] = ss

    # Build output
    forecast = []
    for i, wdt in enumerate(hourly_dts):
        date_key = wdt.strftime('%Y-%m-%d')
        forecast.append({
            "time": wdt.strftime('%Y-%m-%dT%H:%M') + 'Z',
            "wave_height": round(float(htsgw_h[i]), 2) if not np.isnan(htsgw_h[i]) else None,
            "wave_period": round(float(perpw_h[i]), 1) if not np.isnan(perpw_h[i]) else None,
            "wave_direction": round(float(dirpw_h[i]), 1) if not np.isnan(dirpw_h[i]) else None,
            "wind_wave_height": round(float(wvhgt_h[i]), 2) if not np.isnan(wvhgt_h[i]) else None,
            "wind_wave_period": round(float(wvper_h[i]), 1) if not np.isnan(wvper_h[i]) else None,
            "wind_speed": None,
            "wind_direction": None,
            "sunrise": sunrise_map.get(date_key),
            "sunset": sunset_map.get(date_key),
        })

    logger.info(f"  NOMADS point forecast: {len(forecast)} hourly steps")
    return forecast

def _fill_nan_nearest(grid_2d, max_iterations=None, min_valid_neighbors=1):
    """Fill NaN values in a 2D grid with nearest non-NaN value.

    min_valid_neighbors: require this many of the 4 orthogonal neighbors to
    be non-NaN before filling. =1 is the original behavior (fill from any
    single valid neighbor). =2 restricts fill to cells that border *actual*
    ocean data, which prevents open-ocean wave values from being smeared
    onto land cells through narrow inlets and capes.
    """
    filled = grid_2d.copy()
    if max_iterations is None:
        max_iterations = max(filled.shape)
    for _ in range(max_iterations):
        if not np.any(np.isnan(filled)):
            break
        padded = np.pad(filled, 1, constant_values=np.nan)
        neighbors = []
        for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            neighbors.append(
                padded[1+dy:1+dy+filled.shape[0], 1+dx:1+dx+filled.shape[1]]
            )
        # Per-cell count of valid orthogonal neighbors
        valid_count = sum(~np.isnan(n) for n in neighbors)
        eligible = np.isnan(filled) & (valid_count >= min_valid_neighbors)
        if not np.any(eligible):
            break
        # Use the mean of valid neighbors as the fill value (more stable than
        # picking one direction's value). Suppress the empty-slice warning
        # numpy emits for all-NaN columns — those cells aren't eligible
        # anyway, so the NaN mean is never written through.
        stack = np.stack(neighbors)
        import warnings as _warnings
        with np.errstate(invalid='ignore'), _warnings.catch_warnings():
            _warnings.simplefilter('ignore', RuntimeWarning)
            mean_neighbor = np.nanmean(stack, axis=0)
        filled[eligible] = mean_neighbor[eligible]
    return filled


def _fill_nan_circular(grid_2d, max_iterations=None, min_valid_neighbors=1):
    """Fill NaN values in a circular field (e.g. wave direction in degrees).

    Naive nearest-neighbor fill is wrong for circular data: 350° and 10°
    average to 180° instead of 0°. Decompose into sin/cos components, fill
    each, recombine via atan2 to preserve circular topology.
    """
    rad = np.deg2rad(grid_2d)
    sin_filled = _fill_nan_nearest(np.sin(rad), max_iterations, min_valid_neighbors)
    cos_filled = _fill_nan_nearest(np.cos(rad), max_iterations, min_valid_neighbors)
    result = np.rad2deg(np.arctan2(sin_filled, cos_filled)) % 360
    # Cells that remained NaN in either component stay NaN in the output
    result[np.isnan(sin_filled) | np.isnan(cos_filled)] = np.nan
    return result

def _get_grid_from_nomads(lat_min, lat_max, lon_min, lon_max):
    """
    Fetch gridded data from NOMADS GFS-Wave Atlantic 0.16deg.
    Returns dict in the same format as _get_grid_from_erddap.
    """
    base_url = _find_latest_nomads_cycle()
    if not base_url:
        return None

    lon_min_360 = lon_min % 360
    lon_max_360 = lon_max % 360

    # Grid indices
    lat_lo = max(0, _nomads_lat_index(lat_min))
    lat_hi = _nomads_lat_index(min(lat_max, GFSWAVE_ATL_LAT_MAX))
    lon_lo = max(0, _nomads_lon_index(max(lon_min_360, GFSWAVE_ATL_LON_MIN)))
    lon_hi = _nomads_lon_index(min(lon_max_360, GFSWAVE_ATL_LON_MAX))

    # First 48 time steps = 6 days at 3-hourly
    time_slice = "[0:1:47]"
    lat_slice = f"[{lat_lo}:1:{lat_hi}]"
    lon_slice = f"[{lon_lo}:1:{lon_hi}]"

    # Fetch waves + wind from NOMADS (wind U/V at same 0.16° resolution)
    variables = ["htsgwsfc", "perpwsfc", "dirpwsfc", "ugrdsfc", "vgrdsfc"]

    logger.info(f"Grid forecast: fetching NOMADS GFS-Wave for ({lat_min},{lon_min}) to ({lat_max},{lon_max})...")
    data = _fetch_nomads_opendap(base_url, variables, time_slice, lat_slice, lon_slice)
    logger.info(f"  NOMADS grid: {len(data['times'])} times, {len(data['lats'])}x{len(data['lons'])} grid")

    # Convert lons from 0-360 to -180..180
    lons = [lo - 360 if lo > 180 else lo for lo in data['lons']]
    lons_360 = data['lons']
    wave_dts = data['times']  # already datetime objects

    # Fill coastal wave gaps. min_valid_neighbors=2 prevents the model's
    # open-ocean Hs from being smeared inland through narrow capes/inlets —
    # a cell is only filled when at least two of its four orthogonal
    # neighbors carry valid ocean data, so we don't extrapolate from a
    # single ocean cell on a corner.
    wave_height = data['grids']['htsgwsfc'].copy()
    wave_period = data['grids']['perpwsfc'].copy()
    wave_dir = data['grids']['dirpwsfc'].copy()
    for t in range(wave_height.shape[0]):
        wave_height[t] = _fill_nan_nearest(wave_height[t], max_iterations=3, min_valid_neighbors=2)
        wave_period[t] = _fill_nan_nearest(wave_period[t], max_iterations=3, min_valid_neighbors=2)
        # Direction is a circular field — naive nearest fill averages 350°+10° to 180°
        wave_dir[t] = _fill_nan_circular(wave_dir[t], max_iterations=3, min_valid_neighbors=2)

    # Compute wind from NOMADS U/V (same 0.16° grid as waves)
    # Wind blows over land too — fill all NaN so arrows appear inland
    ugrd = data['grids']['ugrdsfc'].copy()
    vgrd = data['grids']['vgrdsfc'].copy()
    for t in range(ugrd.shape[0]):
        ugrd[t] = _fill_nan_nearest(ugrd[t])
        vgrd[t] = _fill_nan_nearest(vgrd[t])
    wind_speed = np.sqrt(ugrd**2 + vgrd**2) * 3.6  # m/s -> km/h
    wind_dir = (270 - np.degrees(np.arctan2(vgrd, ugrd))) % 360

    # Detect stale wind: NOMADS repeats the last valid wind grid for later timesteps.
    # Require 2+ consecutive identical grids before declaring staleness.
    consecutive_same = 0
    stale_start = None
    for t in range(1, wind_speed.shape[0]):
        if np.allclose(wind_speed[t], wind_speed[t - 1], atol=0.01) and \
           np.allclose(wind_dir[t], wind_dir[t - 1], atol=0.01):
            consecutive_same += 1
            if consecutive_same >= 2 and stale_start is None:
                stale_start = t - 1  # first stale timestep
        else:
            consecutive_same = 0
    if stale_start is not None:
        logger.info(f"  Wind staleness detected at timestep {stale_start}/{wind_speed.shape[0]}, zeroing stale wind data")
        wind_speed[stale_start:] = 0.0
        wind_dir[stale_start:] = 0.0

    # Replace remaining NaN with 0 for JSON serialization
    wave_height = np.nan_to_num(wave_height, nan=0.0)
    wave_period = np.nan_to_num(wave_period, nan=0.0)
    wave_dir = np.nan_to_num(wave_dir, nan=0.0)
    wind_speed = np.nan_to_num(wind_speed, nan=0.0)
    wind_dir = np.nan_to_num(wind_dir, nan=0.0)

    return {
        "lats": [float(la) for la in data['lats']],
        "lons": [float(lo) for lo in lons],
        "times": [dt.strftime('%Y-%m-%dT%H:%M') + 'Z' for dt in wave_dts],
        **_grid_fields(wave_height, wave_period, wave_dir,
                      wind_speed, wind_dir),
    }

# ---------------------------------------------------------------------------
# The gfswave wave store: model data without ERDDAP.
#
# A GitHub Action (.github/workflows/wave-artifacts.yml) decodes NOAA's
# gfswave.global.0p25 grib2 files from NODD S3 -- the grib work happens in CI,
# never here -- and publishes compact float16 npz artifacts to the orphan
# wave-data branch. A background thread syncs them into module-level numpy
# arrays, and both grid endpoints serve slices from RAM. ERDDAP, a single
# degraded server since the 2026-08-25 consolidation, becomes the last
# resort instead of the load-bearing path.
#
# basin.npz: global 2-degree, 3-hourly f000-f384 (129 frames), 14 fields --
# combined seas, surface wind, and three partitioned swell trains. Frames
# beyond f168 exist for server-side storm watch, never for the wire.
# tiles/tile_{lat0}_{lon0}.npz: 0.25-degree, hourly f000-f120, five fields,
# 20-degree core + 2.5-degree halo so every map-forecast bbox around a
# covered spot fits inside exactly one tile.

WAVE_DATA_URL = os.environ.get(
    'WAVE_DATA_URL',
    'https://raw.githubusercontent.com/ajkammerer93/surf_dash/wave-data')
WAVE_DATA_DIR = os.environ.get('WAVE_DATA_DIR')   # local/test override
WAVE_SYNC_INTERVAL_S = 600
# Gate on the manifest's built_at, not the cycle time: the newest complete
# cycle is legitimately 5-11h old (6h cadence + ~5h publish latency), but a
# manifest that has not been REBUILT in 12h means the pipeline is dead and
# the fallback chain should take over.
WAVE_ARTIFACT_MAX_AGE_S = 12 * 3600
WAVE_TILE_LRU = 4
WAVE_BASIN_CLIENT_FRAMES = 57      # f000-f168 equivalent: 7 days at 3-hourly

_WAVE_BASIN_KEYS = ('htsgw', 'perpw', 'dirpw', 'wind', 'wdir',
                    'sw1h', 'sw1p', 'sw1d', 'sw2h', 'sw2p', 'sw2d',
                    'sw3h', 'sw3p', 'sw3d')
_WAVE_TILE_KEYS = ('htsgw', 'perpw', 'dirpw', 'wind', 'wdir')

_wave_basin = None                  # swapped whole; readers grab one ref
_wave_basin_lock = threading.Lock() # writers only
_wave_tiles = OrderedDict()         # (cycle, 'lat0_lon0') -> tile dict
_wave_tiles_lock = threading.Lock()


def _wave_fetch(relpath, timeout=60):
    """One artifact file as bytes, from the local override or the data branch."""
    if WAVE_DATA_DIR:
        with open(os.path.join(WAVE_DATA_DIR, relpath), 'rb') as f:
            return f.read()
    resp = requests.get(f"{WAVE_DATA_URL}/{relpath}", timeout=timeout)
    resp.raise_for_status()
    return resp.content


def _load_wave_npz(data, required_keys, frames):
    """npz bytes -> {key: float16 ndarray}, validated before anything is kept.

    A half-valid artifact must be rejected whole: swapping in a store with a
    missing field would move the failure from load time (loud, logged) to
    request time (a KeyError inside every basin response).
    """
    npz = np.load(io.BytesIO(data))
    store = {}
    for key in ('times', 'lats', 'lons') + tuple(required_keys):
        if key not in npz.files:
            raise ValueError(f"wave artifact missing key {key}")
        store[key] = npz[key]
    nt, ny, nx = frames, len(store['lats']), len(store['lons'])
    for key in required_keys:
        if store[key].shape != (nt, ny, nx):
            raise ValueError(
                f"wave artifact {key} has shape {store[key].shape}, "
                f"expected {(nt, ny, nx)}")
    if len(store['times']) != nt:
        raise ValueError("wave artifact times axis does not match frames")
    if not np.all(np.diff(store['lats']) > 0):
        raise ValueError("wave artifact lats must be ascending")
    return store


def _wave_store_fresh():
    """The current basin store, or None when the pipeline is stale/absent."""
    store = _wave_basin
    if store is None:
        return None
    if time.time() - store['built_at_epoch'] > WAVE_ARTIFACT_MAX_AGE_S:
        return None
    return store


def _wave_sync_once():
    """Fetch the manifest and, on a cycle change, swap in a new basin store."""
    global _wave_basin
    manifest = json.loads(_wave_fetch('manifest.json', timeout=20))
    current = _wave_basin
    if current is not None and current['cycle'] == manifest['cycle']:
        # Same cycle, fresher build stamp (the workflow reruns hourly and
        # exits early; built_at only moves on a real rebuild).
        current['built_at_epoch'] = _parse_manifest_built_at(manifest)
        return False
    raw = _wave_fetch('basin.npz', timeout=120)
    store = _load_wave_npz(raw, _WAVE_BASIN_KEYS, frames=129)
    # The client grid rides in the same file at its own resolution: 3-degree,
    # 57 frames. 2-degree was measured at 3.0 MB brotli / ~28 MB parsed for
    # the default response -- the exact regression the v0.11.69 payload work
    # existed to kill -- so the wire keeps the resolution the budget was
    # proven at and the 2-degree fields above stay server-side for analysis.
    npz = np.load(io.BytesIO(raw))
    for key in ('client_lats', 'client_lons') + tuple(
            'client_' + k for k in _WAVE_TILE_KEYS + ('sw1h', 'sw1p', 'sw1d')):
        if key not in npz.files:
            raise ValueError(f"wave artifact missing key {key}")
        store[key] = npz[key]
    for k in _WAVE_TILE_KEYS + ('sw1h', 'sw1p', 'sw1d'):
        expected = (WAVE_BASIN_CLIENT_FRAMES,
                    len(store['client_lats']), len(store['client_lons']))
        if store['client_' + k].shape != expected:
            raise ValueError(f"wave artifact client_{k} has shape "
                             f"{store['client_' + k].shape}, expected {expected}")
    store['cycle'] = manifest['cycle']
    store['cycle_epoch'] = int(manifest['cycle_epoch'])
    store['built_at_epoch'] = _parse_manifest_built_at(manifest)
    with _wave_basin_lock:
        _wave_basin = store
    logger.info(f"Wave store synced: cycle {store['cycle']}")
    return True


def _parse_manifest_built_at(manifest):
    return datetime.strptime(
        manifest['built_at'], '%Y-%m-%dT%H:%M:%SZ'
    ).replace(tzinfo=timezone.utc).timestamp()


def _wave_sync_loop():
    # First pass immediately: this is what makes a fresh deploy warm in
    # seconds instead of waiting minutes for the ERDDAP warmer.
    while True:
        try:
            _wave_sync_once()
        except Exception as e:
            logger.warning(f"Wave store sync failed: {e}")
        time.sleep(WAVE_SYNC_INTERVAL_S)


def _wave_lons_to_signed(lons):
    """Stored 0..360 order -> -180..180 VALUES in the same order. The client
    reorders columns itself (lonColumnOrder); emitting sorted lons here would
    silently double-reorder."""
    return [round(float(((l + 180.0) % 360.0) - 180.0), 3) for l in lons]


def _basin_from_wave_store():
    """Assemble the /api/ocean-basin payload from the RAM store, or None."""
    store = _wave_store_fresh()
    if store is None:
        return None
    times = store['times'][:WAVE_BASIN_CLIENT_FRAMES]
    now = time.time()
    # Start at the newest frame at or before now; the cycle is typically
    # 5-11h old, so this drops 2-4 already-past frames and serves the
    # remaining ~6.5 forecast days -- the same shape the ERDDAP path
    # produced with its walk-the-clock-back start.
    start = max(0, int(np.searchsorted(times, now, side='right')) - 1)

    def field(key):
        # float64, not float32: np.round on float32 emits Python floats like
        # 1.2999999523162842, which tripled the JSON payload before anyone
        # saw a wrong number.
        return np.nan_to_num(
            store['client_' + key][start:].astype(np.float64), nan=0.0)

    result = {
        'times': [datetime.fromtimestamp(int(t), timezone.utc)
                  .strftime('%Y-%m-%dT%H:%MZ') for t in times[start:]],
        'lats': [round(float(v), 3) for v in store['client_lats']],
        'lons': _wave_lons_to_signed(store['client_lons']),
        'source': 'gfswave',
    }
    result.update(_grid_fields(
        field('htsgw'), field('perpw'), field('dirpw'),
        field('wind'), field('wdir')))
    # The primary swell partition rides in the same cached object and is
    # filtered off the wire unless ?fields=swell asks for it -- the same
    # arrangement wind has had since v0.11.69.
    for out_name, key in (('swell_height', 'sw1h'), ('swell_period', 'sw1p'),
                          ('swell_direction', 'sw1d')):
        result[out_name] = _round_grid(field(key), GRID_ROUNDING[out_name])
    return result


# ---------------------------------------------------------------------------
# Basin situational awareness: storm watch and incoming swell trains.
#
# Both read the 2-degree analysis fields of the wave store -- the resolution
# the wire deliberately does not carry. Storm tracks are computed once per
# model cycle and cached at module scope; the per-spot work (bearing window,
# land shadow, ETA) is a few hundred microseconds against the cached tracks.

STORM_WIND_KMH = 45.0          # sustained near-gale: sea is actively building
STORM_HSGW_M = 4.0
STORM_MIN_CELLS = 3            # < 3 cells at 2 deg is noise, not a system
STORM_MIN_FRAMES = 4           # 12h at 3-hourly: fetch DURATION makes swell
STORM_TRACK_MATCH_KM = 600.0
STORM_MAX_DISTANCE_KM = 12000.0
STORM_BEARING_WINDOW_DEG = 80.0   # matches the frontend swell-window cone
STORM_SHADOW_SAMPLES = 24
STORM_SHADOW_MAX_LAND = 0.20
# Deep-water group velocity, the same constant the narrative and the client
# rings already use: cg = 0.78 * T (m/s) = 2.808 * T (km/h).
GROUP_VELOCITY_KMH_PER_S = 2.808

INCOMING_MIN_HEIGHT_M = 0.4
INCOMING_MIN_PERIOD_S = 8.0

_storm_tracks_cache = {'cycle': None, 'tracks': None}
_storm_tracks_lock = threading.Lock()


def _initial_bearing(lat1, lon1, lat2, lon2):
    """Great-circle initial bearing from point 1 toward point 2, degrees."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlon = math.radians(lon2 - lon1)
    x = math.sin(dlon) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dlon)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def _great_circle_point(lat1, lon1, lat2, lon2, f):
    """Point a fraction f along the great circle between two points."""
    p1, l1 = math.radians(lat1), math.radians(lon1)
    p2, l2 = math.radians(lat2), math.radians(lon2)
    d = 2 * math.asin(math.sqrt(
        math.sin((p2 - p1) / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin((l2 - l1) / 2) ** 2))
    if d == 0:
        return lat1, lon1
    a = math.sin((1 - f) * d) / math.sin(d)
    b = math.sin(f * d) / math.sin(d)
    x = a * math.cos(p1) * math.cos(l1) + b * math.cos(p2) * math.cos(l2)
    y = a * math.cos(p1) * math.sin(l1) + b * math.cos(p2) * math.sin(l2)
    z = a * math.sin(p1) + b * math.sin(p2)
    return (math.degrees(math.atan2(z, math.sqrt(x * x + y * y))),
            math.degrees(math.atan2(y, x)))


def _basin_cell_index(store, lat, lon):
    """Row/col of the 2-degree analysis cell nearest a point (lon 0..360)."""
    lats, lons = store['lats'], store['lons']
    ri = int(np.clip(np.searchsorted(lats, lat), 0, len(lats) - 1))
    ci = int(np.clip(np.searchsorted(lons, lon % 360.0), 0, len(lons) - 1))
    return ri, ci


def _nearest_ocean_cell(store, lat, lon, max_radius=4):
    """Spiral out from the nearest cell to the nearest FINITE (ocean) cell --
    a shoreline spot's nearest 2-degree cell is frequently land."""
    ri, ci = _basin_cell_index(store, lat, lon)
    htsgw0 = store['htsgw'][0]
    ny, nx = htsgw0.shape
    for radius in range(0, max_radius + 1):
        best = None
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if max(abs(dr), abs(dc)) != radius:
                    continue
                r, c = ri + dr, (ci + dc) % nx
                if 0 <= r < ny and np.isfinite(htsgw0[r, c]):
                    d = (dr * dr + dc * dc)
                    if best is None or d < best[0]:
                        best = (d, r, c)
        if best is not None:
            return best[1], best[2]
    return None


def _cluster_storm_mask(mask):
    """Connected components on a lat/lon mask, wrapping in LONGITUDE only.

    Hand-rolled BFS: the mask is sparse (a few hundred cells on a stormy
    frame) and scipy is not a dependency this app has or wants.
    """
    ny, nx = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    clusters = []
    rows, cols = np.nonzero(mask)
    for r0, c0 in zip(rows, cols):
        if seen[r0, c0]:
            continue
        queue = [(r0, c0)]
        seen[r0, c0] = True
        cells = []
        while queue:
            r, c = queue.pop()
            cells.append((r, c))
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, (c + dc) % nx
                if 0 <= rr < ny and mask[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    queue.append((rr, cc))
        clusters.append(cells)
    return clusters


def _storm_tracks(store):
    """Storm systems tracked across the full 16-day analysis window.

    A track is a sequence of frame-clusters whose centroids stay within
    STORM_TRACK_MATCH_KM between consecutive frames, persisting at least
    STORM_MIN_FRAMES -- fetch duration is what makes swell, so a 3-hour blob
    is weather, not a source. Cached per model cycle; the scan over 129
    frames costs ~100ms once.
    """
    with _storm_tracks_lock:
        if _storm_tracks_cache['cycle'] == store['cycle']:
            return _storm_tracks_cache['tracks']

    lats, lons = store['lats'], store['lons']
    times = store['times']
    open_tracks = []
    done_tracks = []
    for f in range(len(times)):
        wind = store['wind'][f].astype(np.float32)
        hs = store['htsgw'][f].astype(np.float32)
        perpw = store['perpw'][f].astype(np.float32)
        with np.errstate(invalid='ignore'):
            mask = (wind >= STORM_WIND_KMH) & (hs >= STORM_HSGW_M)
        mask &= np.isfinite(wind) & np.isfinite(hs)
        frame_clusters = []
        for cells in _cluster_storm_mask(mask):
            if len(cells) < STORM_MIN_CELLS:
                continue
            rs = np.array([c[0] for c in cells])
            cs = np.array([c[1] for c in cells])
            w = wind[rs, cs]
            # wind-weighted centroid; longitudes via circular mean so a
            # cluster straddling the seam does not average to the antipode
            clat = float(np.average(lats[rs], weights=w))
            lon_rad = np.deg2rad(lons[cs])
            clon = float(np.rad2deg(np.arctan2(
                np.average(np.sin(lon_rad), weights=w),
                np.average(np.cos(lon_rad), weights=w)))) % 360.0
            frame_clusters.append({
                'frame': f, 'time': int(times[f]),
                'lat': clat, 'lon': clon,
                'max_wind': float(np.max(w)),
                'max_hs': float(np.max(hs[rs, cs])),
                'max_period': float(np.nanmax(perpw[rs, cs])) if np.isfinite(
                    perpw[rs, cs]).any() else 0.0,
                'cells': len(cells),
            })
        still_open = []
        for track in open_tracks:
            last = track[-1]
            matched = None
            for i, cl in enumerate(frame_clusters):
                if haversine_distance(last['lat'],
                                      ((last['lon'] + 180) % 360) - 180,
                                      cl['lat'],
                                      ((cl['lon'] + 180) % 360) - 180)                         <= STORM_TRACK_MATCH_KM:
                    matched = i
                    break
            if matched is not None:
                track.append(frame_clusters.pop(matched))
                still_open.append(track)
            else:
                done_tracks.append(track)
        open_tracks = still_open + [[cl] for cl in frame_clusters]
    done_tracks.extend(open_tracks)
    tracks = [t for t in done_tracks if len(t) >= STORM_MIN_FRAMES]

    with _storm_tracks_lock:
        _storm_tracks_cache['cycle'] = store['cycle']
        _storm_tracks_cache['tracks'] = tracks
    return tracks


def _land_fraction_between(store, lat1, lon1, lat2, lon2):
    """Share of great-circle samples between two points that land on the
    basin's own land mask (NaN cells). The first and last 10% are skipped:
    both endpoints are NEAR coasts by construction and would always count."""
    htsgw0 = store['htsgw'][0]
    land = 0
    total = 0
    for i in range(STORM_SHADOW_SAMPLES):
        f = 0.10 + 0.80 * (i / (STORM_SHADOW_SAMPLES - 1))
        plat, plon = _great_circle_point(lat1, lon1, lat2, lon2, f)
        r, c = _basin_cell_index(store, plat, plon)
        total += 1
        if not np.isfinite(htsgw0[r, c]):
            land += 1
    return land / total if total else 0.0


def _potential_swells(lat, lon, facing_direction):
    """Storm systems whose swell could plausibly reach this spot, with ETAs.

    This is the storm-watch half of the basin pane: honest about being a
    watch, not a forecast -- anything arriving past the 7-day model window
    is tagged 'storm-watch', and the model already shows anything nearer.
    """
    store = _wave_store_fresh()
    if store is None:
        return None
    horizon_epoch = int(store['times'][min(56, len(store['times']) - 1)])
    out = []
    for track in _storm_tracks(store):
        peak = max(track, key=lambda cl: cl['max_wind'])
        storm_lat = peak['lat']
        storm_lon = ((peak['lon'] + 180) % 360) - 180
        dist = haversine_distance(lat, lon, storm_lat, storm_lon)
        if not (200 <= dist <= STORM_MAX_DISTANCE_KM):
            continue
        bearing = _initial_bearing(lat, lon, storm_lat, storm_lon)
        if facing_direction is not None:
            diff = abs((bearing - facing_direction + 180) % 360 - 180)
            if diff > STORM_BEARING_WINDOW_DEG:
                continue
        if _land_fraction_between(store, lat, lon, storm_lat, storm_lon)                 > STORM_SHADOW_MAX_LAND:
            continue
        period = max(peak['max_period'], 8.0)
        cg = GROUP_VELOCITY_KMH_PER_S * period
        eta = peak['time'] + (dist / cg) * 3600.0
        eta_late = peak['time'] + (dist / (GROUP_VELOCITY_KMH_PER_S
                                           * 0.8 * period)) * 3600.0
        if eta_late < time.time():
            continue                     # swell would already have passed
        out.append({
            'bearing': round(bearing),
            'compass': degrees_to_compass(bearing),
            'lat': round(storm_lat, 1),
            'lon': round(storm_lon, 1),
            'distance_km': round(dist, -1),
            'max_wind_kmh': round(peak['max_wind']),
            'peak_period_s': round(period, 1),
            'storm_time_utc': datetime.fromtimestamp(
                peak['time'], timezone.utc).strftime('%Y-%m-%dT%H:%MZ'),
            'eta_utc': datetime.fromtimestamp(
                eta, timezone.utc).strftime('%Y-%m-%dT%H:%MZ'),
            'eta_late_utc': datetime.fromtimestamp(
                eta_late, timezone.utc).strftime('%Y-%m-%dT%H:%MZ'),
            'confidence': 'forecast' if eta <= horizon_epoch else 'storm-watch',
        })
    out.sort(key=lambda p: p['eta_utc'])
    return out[:5]


def _incoming_swells(lat, lon):
    """Swell trains at this spot's basin cell over the 7-day window, from the
    partitioned fields the wire does not carry: per partition, contiguous
    runs of height >= 0.4m and period >= 8s become events with a direction, a
    period band, a peak, and a phase label."""
    store = _wave_store_fresh()
    if store is None:
        return None
    cell = _nearest_ocean_cell(store, lat, lon)
    if cell is None:
        return None
    ri, ci = cell
    times = store['times'][:57]
    now = time.time()
    events = []
    for part in ('sw1', 'sw2', 'sw3'):
        h = store[part + 'h'][:57, ri, ci].astype(np.float32)
        pperiod = store[part + 'p'][:57, ri, ci].astype(np.float32)
        d = store[part + 'd'][:57, ri, ci].astype(np.float32)
        with np.errstate(invalid='ignore'):
            active = (h >= INCOMING_MIN_HEIGHT_M) & (pperiod >= INCOMING_MIN_PERIOD_S)
        active &= np.isfinite(h) & np.isfinite(pperiod)
        i = 0
        while i < len(active):
            if not active[i]:
                i += 1
                continue
            j = i
            while j < len(active) and active[j]:
                j += 1
            seg_h, seg_p, seg_d = h[i:j], pperiod[i:j], d[i:j]
            if int(times[j - 1]) >= now and (j - i) >= 2:
                peak_idx = i + int(np.argmax(seg_h))
                rad = np.deg2rad(seg_d[np.isfinite(seg_d)])
                mean_dir = float(np.rad2deg(math.atan2(
                    float(np.mean(np.sin(rad))),
                    float(np.mean(np.cos(rad)))))) % 360.0 if rad.size else None
                peak_t = int(times[peak_idx])
                if peak_t - now > 12 * 3600:
                    phase = 'building'
                elif now - peak_t > 12 * 3600:
                    phase = 'fading'
                else:
                    phase = 'peaking'
                events.append({
                    'partition': part,
                    'direction': round(mean_dir) if mean_dir is not None else None,
                    'compass': degrees_to_compass(mean_dir)
                    if mean_dir is not None else None,
                    'period_min_s': round(float(np.min(seg_p)), 1),
                    'period_max_s': round(float(np.max(seg_p)), 1),
                    'peak_height_m': round(float(np.max(seg_h)), 2),
                    'peak_time_utc': datetime.fromtimestamp(
                        peak_t, timezone.utc).strftime('%Y-%m-%dT%H:%MZ'),
                    'starts_utc': datetime.fromtimestamp(
                        int(times[i]), timezone.utc).strftime('%Y-%m-%dT%H:%MZ'),
                    'phase': phase,
                })
            i = j
    events.sort(key=lambda e: (e['peak_time_utc']))
    return events[:6]


def degrees_to_compass(deg):
    dirs = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
            'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']
    return dirs[round(deg / 22.5) % 16]


def _tile_key_for(lat, lon):
    lat0 = int(math.floor(lat / 20.0) * 20)
    lon0 = int(math.floor(lon / 20.0) * 20)
    return lat0, lon0


def _load_wave_tile(lat0, lon0):
    """Tile store for one 20-degree cell, LRU-cached per cycle.

    The download runs OUTSIDE the lock -- a 1-2s fetch must not serialize
    every other tile reader behind it; the price is a rare duplicate fetch
    when two requests race for the same cold tile, which is cheaper.
    """
    store = _wave_store_fresh()
    if store is None:
        return None
    key = (store['cycle'], f"{lat0}_{lon0}")
    with _wave_tiles_lock:
        tile = _wave_tiles.get(key)
        if tile is not None:
            _wave_tiles.move_to_end(key)
            return tile
    try:
        raw = _wave_fetch(f"tiles/tile_{lat0}_{lon0}.npz", timeout=60)
        tile = _load_wave_npz(raw, _WAVE_TILE_KEYS, frames=121)
    except Exception as e:
        logger.info(f"No wave tile {lat0},{lon0}: {e}")
        return None
    with _wave_tiles_lock:
        _wave_tiles[key] = tile
        _wave_tiles.move_to_end(key)
        while len(_wave_tiles) > WAVE_TILE_LRU:
            _wave_tiles.popitem(last=False)
    return tile


def _grid_from_wave_tile(lat_min, lat_max, lon_min, lon_max):
    """The /api/map-forecast payload sliced from a tile in RAM, or None.

    Hourly at 0.25 degrees -- finer than the 0.5-degree ERDDAP grid this
    replaces. The horizon is ~5 days (hourly f000-f120 minus the cycle's
    publish latency) against ERDDAP's ~7; the local view is the detail
    layer and the basin covers the week, so the trade is resolution and
    instant serving for tail length.
    """
    center_lat = (lat_min + lat_max) / 2.0
    center_lon = (lon_min + lon_max) / 2.0
    tile = _load_wave_tile(*_tile_key_for(center_lat, center_lon))
    if tile is None:
        return None
    lats, lons = tile['lats'], tile['lons']
    if not (lats[0] <= lat_min and lat_max <= lats[-1]
            and lons[0] <= lon_min and lon_max <= lons[-1]):
        return None      # bbox leaks past the halo; let the fallback try
    ri = np.where((lats >= lat_min) & (lats <= lat_max))[0]
    ci = np.where((lons >= lon_min) & (lons <= lon_max))[0]
    if ri.size < 2 or ci.size < 2:
        return None

    times = tile['times']
    now = time.time()
    start = int(np.searchsorted(times, now, side='right')) - 1
    start = max(0, start - 1)          # keep one past hour for interpolation

    def field(key):
        # float64 for the same JSON-repr reason as the basin producer
        return np.nan_to_num(
            tile[key][start:, ri[0]:ri[-1] + 1, ci[0]:ci[-1] + 1]
            .astype(np.float64), nan=0.0)

    result = {
        'times': [datetime.fromtimestamp(int(t), timezone.utc)
                  .strftime('%Y-%m-%dT%H:%MZ') for t in times[start:]],
        'lats': [round(float(v), 3) for v in lats[ri[0]:ri[-1] + 1]],
        'lons': [round(float(v), 3) for v in lons[ci[0]:ci[-1] + 1]],
        'source': 'gfswave',
    }
    result.update(_grid_fields(
        field('htsgw'), field('perpw'), field('dirpw'),
        field('wind'), field('wdir')))
    return result


def get_grid_weather_data(lat_min, lat_max, lon_min, lon_max):
    """Local grid: wave store tile first (RAM, hourly 0.25-degree), then the
    ERDDAP chain as the breaker-guarded last resort."""
    from_tile = _grid_from_wave_tile(lat_min, lat_max, lon_min, lon_max)
    if from_tile is not None:
        return from_tile
    return _get_grid_weather_data_upstream(lat_min, lat_max, lon_min, lon_max)


def _get_grid_weather_data_upstream(lat_min, lat_max, lon_min, lon_max):
    """
    Fetches gridded wave and wind data for local map display.
    Uses NOMADS GFS-Wave Atlantic 0.16deg if in coverage, falls back to ERDDAP.
    """
    center_lat = (lat_min + lat_max) / 2
    center_lon = (lon_min + lon_max) / 2
    if _in_gfswave_atlantic_coverage(center_lat, center_lon):
        try:
            result = _get_grid_from_nomads(lat_min, lat_max, lon_min, lon_max)
            if result:
                return result
            logger.warning("NOMADS grid forecast returned no data, falling back to ERDDAP")
        except Exception as e:
            logger.warning(f"NOMADS grid forecast failed, falling back to ERDDAP: {e}")
            traceback.print_exc()
    return _get_grid_from_erddap(lat_min, lat_max, lon_min, lon_max)

def _get_grid_from_erddap(lat_min, lat_max, lon_min, lon_max):
    """
    Fetches gridded wave and wind data from ERDDAP for local map display.
    WW3 at native 0.5deg resolution and native HOURLY cadence -- deliberately
    finer than the basin's 3-hourly, and deliberately not matched to it.

    That asymmetry used to be a live bug rather than a choice. The swell map
    drives this grid and the global basin from one time slider, and the client
    resolved the basin frame by INDEX, so slider position i meant hour i here
    and hour 3i on the basin overlay -- zooming out showed a field up to five
    days from the time on the badge, and past index 55 the basin froze on its
    last frame. It went unnoticed because NOMADS served this path at 3-hourly
    and matched by luck; when NOMADS retired (SCN 25-81, see
    _find_latest_nomads_cycle) every request fell through to here and the
    mismatch became what the site did.

    v0.11.70 fixed it twice: the client now resolves frames by TIMESTAMP
    (frameIndexForTime), and this fetch was strided to 3-hourly to match. The
    stride was the weaker of the two -- it bought nothing the timestamp lookup
    did not already guarantee, and it cost the slider two thirds of its
    resolution, since the wave data really is hourly and a surfer scrubbing for
    a window wants the hour. So the stride is gone and the timestamp lookup
    carries it. Do not "restore" the stride for consistency: the axes are
    allowed to differ, and the client is written on that basis.

    Wind is left unstrided too. GFS is natively 3-hourly, so a stride here
    would have made it 9-hourly -- too coarse to interpolate onto an hourly
    wave axis, which is what _interpolate_wind_to_hourly exists to do.
    """
    try:
        # Convert lon bounds to 0-360 for ERDDAP
        lon_min_360 = lon_min % 360
        lon_max_360 = lon_max % 360
        lat_range = f"({lat_min}):({lat_max})"
        lon_range = f"({lon_min_360}):({lon_max_360})"

        # Budget arithmetic matters here, because this runs sequentially with
        # the wind fetch below and gunicorn cuts the request at 180s: waves
        # 55+40 plus wind 30+40 is 165s worst case, and that only happens when
        # all four mirrors are dead, in which case the panel was lost anyway.
        # Give a chain more than the worker budget and one degraded mirror
        # stops being a slow panel and starts being a killed worker.
        wave_json = _fetch_erddap_grid_chain(
            WW3_WAVE_MIRRORS, (55, 40),
            variables=["Thgt", "Tper", "Tdir"],
            lat_range=lat_range,
            lon_range=lon_range,
            depth=0,
            label=f"Grid forecast WW3 waves ({lat_min},{lon_min})-({lat_max},{lon_max})",
        )
        wave = _parse_erddap_to_grids(wave_json, ["Thgt", "Tper", "Tdir"])
        wave_dts = [_parse_erddap_time(t) for t in wave['times']]
        logger.info(f"  Wave data: {len(wave['times'])} times, {len(wave['lats'])}x{len(wave['lons'])} grid")

        wind_json = _fetch_erddap_grid_chain(
            GFS_WIND_MIRRORS, (30, 40),
            variables=["ugrd10m", "vgrd10m"],
            lat_range=lat_range,
            lon_range=lon_range,
            depth=None,
            label="Grid forecast GFS wind",
        )
        wind = _parse_erddap_to_grids(wind_json, ["ugrd10m", "vgrd10m"])
        logger.info(f"  Wind data: {len(wind['times'])} times, {len(wind['lats'])}x{len(wind['lons'])} grid")

        lats = wave['lats']
        lons_360 = wave['lons']
        lons = [lo - 360 if lo > 180 else lo for lo in lons_360]

        # Interpolate wind to hourly using shared helper
        wind_speed_grid, wind_dir_grid = _interpolate_wind_to_hourly(
            wind, wave_dts, wave['lats'], lons_360
        )

        # Wave grids
        wave_height_grid = wave['grids']['Thgt'].copy()
        wave_period_grid = wave['grids']['Tper'].copy()
        wave_dir_grid = wave['grids']['Tdir'].copy()

        # Replace NaN with 0 for JSON serialization
        wave_height_grid = np.nan_to_num(wave_height_grid, nan=0.0)
        wave_period_grid = np.nan_to_num(wave_period_grid, nan=0.0)
        wave_dir_grid = np.nan_to_num(wave_dir_grid, nan=0.0)
        wind_speed_grid = np.nan_to_num(wind_speed_grid, nan=0.0)
        wind_dir_grid = np.nan_to_num(wind_dir_grid, nan=0.0)

        return {
            "lats": [float(la) for la in lats],
            "lons": [float(lo) for lo in lons],
            "times": [dt.strftime('%Y-%m-%dT%H:%M') + 'Z' for dt in wave_dts],
            **_grid_fields(wave_height_grid, wave_period_grid, wave_dir_grid,
                          wind_speed_grid, wind_dir_grid),
        }

    except Exception as e:
        logger.error(f"Error fetching grid data from ERDDAP: {e}")
        traceback.print_exc()
        return None

COMPASS_DIRS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
                'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']

def _deg_to_cardinal(deg):
    """Convert a compass bearing in degrees to a 16-point cardinal label."""
    if deg is None:
        return ''
    return COMPASS_DIRS[round(deg / 22.5) % 16]


# Hand-curated seasonal climatology notes keyed by state code. Used in the
# SSR block to give Googlebot (and humans on slow connections) unique
# per-region indexable content even when no live forecast is cached.
_SEASONAL_NOTES = {
    'NC': "Hurricane season (Aug–Nov) brings the most consistent groundswell; nor'easters from late autumn through winter produce powerful but stormier conditions.",
    'VA': "Best swells arrive with hurricanes (Aug–Oct) and winter nor'easters; summer mornings often offer the cleanest small wind swell.",
    'MD': "Hurricane swells in late summer through autumn dominate the season; winter storms add shorter-period wind swell windows.",
    'NJ': "Hurricane season (Aug–Oct) brings the best groundswells; spring and fall transitions deliver clean nor'easter energy.",
    'NY': "Nor'easters from late autumn through winter generate the heaviest surf; summer brings small but clean tropical swell windows.",
    'CT': "Sheltered Long Island Sound limits swell exposure; best windows come from large southerly hurricane swells and rare nor'easter wrap.",
    'RI': "Hurricane swells (Aug–Oct) and winter nor'easters provide the most consistent surf; south-facing breaks work best on tropical systems.",
    'MA': "Cape Cod fires on south and east hurricane swells; the North Shore picks up cleaner nor'easter energy from late autumn through winter.",
    'NH': "Hurricane season and winter nor'easters drive most surf here; water stays cold year-round.",
    'ME': "Summer hurricane swells (Aug–Oct) and winter nor'easters produce the cleanest conditions; expect cold water year-round.",
    'DE': "Hurricane swells in late summer and winter nor'easters dominate; spring and fall transitions offer cleaner conditions.",
    'SC': "Hurricane season (Aug–Nov) and winter nor'easters drive the best surf; summer is generally small.",
    'GA': "Limited swell exposure with hurricane-driven windows in late summer and occasional winter storm pulses.",
    'FL': "Best surf comes from offshore hurricanes (Aug–Nov), winter cold fronts, and the occasional nor'easter pushing south.",
    'AL': "Gulf swells from tropical systems (Jun–Oct) and winter cold fronts produce most rideable conditions.",
    'TX': "Tropical disturbances in the Gulf (Jun–Oct) generate most surf; winter cold fronts produce short windows of wind swell.",
    'CA': "North Pacific winter storms (Dec–Mar) produce the largest groundswells; southern hemisphere swells (May–Sep) bring smaller but cleaner waves.",
    'OR': "North Pacific winter swell (Nov–Mar) is consistently large; summer is small but clean.",
    'WA': "North Pacific winter swell (Nov–Mar) drives most surf; summer is typically small or flat.",
    'HI': "North Shore breaks fire November through March on North Pacific groundswells; summer brings smaller south swells to the South Shore.",
    'PR': "Atlantic winter swells (Nov–Mar) drive the heaviest North Shore surf; trade winds shape the daily window year-round.",
}

def _seasonal_climatology_note(state_code):
    if not state_code:
        return None
    return _SEASONAL_NOTES.get(state_code)


def _find_nearby_spots(lat, lon, exclude_slug=None, count=5, max_km=80,
                       min_count=0):
    """Return the closest forecast locations, preferring those within `max_km`.

    Used for the server-rendered "Nearby Spots" footer block — each entry
    becomes a crawlable internal link to /forecast/<slug>, seeding PageRank
    into the long-tail forecast pages.

    The radius alone left isolated spots stranded: Galveston, Marquette,
    Westport and eight others had no neighbour inside it, so they emitted no
    links and, more importantly, nothing linked back to them. Those orphans
    are exactly the pages Search Console reports as discovered-but-never-
    crawled. So the radius now sets the preference, not a hard floor: if
    fewer than `min_count` spots fall inside it, the nearest ones beyond it
    are appended until the floor is met. Distances are rendered, so a 261-mile
    entry reads as the honest "nothing closer" that it is.

    That padding is opt-in via `min_count` (never more than `count`), so
    `max_km` stays a hard filter for every other caller.
    """
    min_count = min(min_count, count)
    scored = []
    for slug, loc in LOCATION_BY_SLUG.items():
        if exclude_slug and slug == exclude_slug:
            continue
        dist = haversine_distance(lat, lon, loc['lat'], loc['lon'])
        scored.append((dist, {
            'slug': slug,
            'name': loc['name'],
            'distance_km': round(dist, 1),
            'distance_mi': round(dist * 0.621371, 1),
            'state': loc.get('state'),
        }))
    scored.sort(key=lambda item: item[0])

    within = [spot for dist, spot in scored if dist <= max_km][:count]
    if len(within) >= min_count:
        return within

    seen = {spot['slug'] for spot in within}
    for _dist, spot in scored:
        if len(within) >= min_count:
            break
        if spot['slug'] not in seen:
            within.append(spot)
            seen.add(spot['slug'])
    return within


# Nearby-spot links are the main crawl path into the long-tail forecast
# pages, so they are precomputed once at startup rather than recalculated on
# every render, and then patched for reciprocity: proximity is not symmetric,
# so a remote spot can list its nearest neighbour while that neighbour, having
# four closer options, never links back. Key West was left that way -- reachable
# only from /locations, which is precisely the profile of the pages Search
# Console reports as discovered but never crawled.
NEARBY_COUNT = 6
NEARBY_MAX_KM = 150
NEARBY_MIN_COUNT = 4
_NEARBY_BY_SLUG = None
_nearby_map_lock = threading.Lock()


def _build_nearby_map():
    nearby = {}
    for slug, loc in LOCATION_BY_SLUG.items():
        nearby[slug] = _find_nearby_spots(
            loc['lat'], loc['lon'], exclude_slug=slug,
            count=NEARBY_COUNT, max_km=NEARBY_MAX_KM, min_count=NEARBY_MIN_COUNT)

    linked = set()
    for spots in nearby.values():
        linked.update(spot['slug'] for spot in spots)

    for slug in LOCATION_BY_SLUG:
        if slug in linked:
            continue
        loc = LOCATION_BY_SLUG[slug]
        host = min(
            (s for s in LOCATION_BY_SLUG if s != slug),
            key=lambda s: haversine_distance(
                loc['lat'], loc['lon'],
                LOCATION_BY_SLUG[s]['lat'], LOCATION_BY_SLUG[s]['lon']),
            default=None)
        if not host:
            continue
        host_loc = LOCATION_BY_SLUG[host]
        dist = haversine_distance(host_loc['lat'], host_loc['lon'],
                                  loc['lat'], loc['lon'])
        nearby[host].append({
            'slug': slug,
            'name': loc['name'],
            'distance_km': round(dist, 1),
            'distance_mi': round(dist * 0.621371, 1),
            'state': loc.get('state'),
        })
        logger.info(f"Nearby map: linked orphan {slug} from {host}")
    return nearby


def _nearby_for_slug(slug):
    """Precomputed nearby list for a known slug, building the map on first
    use -- haversine_distance is defined further down this module, so the map
    cannot be built at import time."""
    global _NEARBY_BY_SLUG
    if _NEARBY_BY_SLUG is None:
        with _nearby_map_lock:
            if _NEARBY_BY_SLUG is None:
                _NEARBY_BY_SLUG = _build_nearby_map()
                logger.info(f"Built nearby map for {len(_NEARBY_BY_SLUG)} spots")
    return _NEARBY_BY_SLUG.get(slug)


def _get_ssr_summary(lat, lon, location=None):
    """Build a server-side-rendered location summary for SEO/crawlers.

    Returns a dict with deterministic location-specific fields (always
    populated) plus an optional `live` block with the current forecast hour
    when the forecast cache is warm. Previously returned None on cache miss
    which left all 126 forecast pages near-duplicate to Googlebot.

    `location` should be the LOCATION_BY_SLUG dict entry for the page; it's
    used for the state code which drives the climatology note and address
    region.
    """
    summary = {
        'lat': round(lat, 4),
        'lon': round(lon, 4),
        'state': (location or {}).get('state'),
        'spot_type': (location or {}).get('spot_type'),
        'orientation_deg': None,
        'orientation_cardinal': '',
        'nearest_buoy_id': None,
        'nearest_buoy_km': None,
        'nearest_tide_station': None,
        'seasonal_note': _seasonal_climatology_note((location or {}).get('state')),
        'live': None,
    }

    # Beach orientation — cached per coord, may return None if inland.
    try:
        orientation = compute_beach_facing_direction(lat, lon)
        if orientation and orientation.get('beach_facing_direction') is not None:
            summary['orientation_deg'] = round(orientation['beach_facing_direction'])
            summary['orientation_cardinal'] = _deg_to_cardinal(orientation['beach_facing_direction'])
    except Exception:
        pass

    # Nearest NDBC buoy — uses the in-memory station list, no network call.
    try:
        nearby = find_nearest_buoys(lat, lon, count=1)
        if nearby:
            summary['nearest_buoy_id'] = nearby[0]['id']
            summary['nearest_buoy_km'] = nearby[0]['distance_km']
    except Exception:
        pass

    # Live forecast overlay — only if the forecast endpoint has cached data.
    # This keeps the SSR call non-blocking.
    try:
        cache_key = f"forecast:{lat:.4f},{lon:.4f}"
        data = _cache.get(cache_key)
        if data and time.time() - data['time'] < CACHE_TTL:
            forecast_list = data['data'].get('forecast', [])
            if forecast_list:
                # Pick the forecast row nearest to "now"
                now = datetime.now(timezone.utc)
                best = forecast_list[0]
                for entry in forecast_list:
                    try:
                        t = datetime.fromisoformat(entry.get('time', '').replace('Z', '+00:00'))
                        if t <= now:
                            best = entry
                        else:
                            break
                    except (ValueError, TypeError, AttributeError):
                        continue
                wh = best.get('wave_height')
                wp = best.get('wave_period')
                ws = best.get('wind_speed')
                wd = best.get('wind_direction')
                condition = 'Fair'
                if wh is not None and wp is not None:
                    if wh < 1:
                        condition = 'Flat'
                    elif wp >= 12:
                        condition = 'Clean ground swell'
                    elif wp >= 9:
                        condition = 'Medium-period swell'
                    else:
                        condition = 'Wind swell'
                    if ws is not None and ws > 20:
                        condition += ', windy'
                summary['live'] = {
                    'wave_height': round(wh, 1) if wh is not None else None,
                    'wave_period': round(wp, 1) if wp is not None else None,
                    'wind_speed': round(ws, 1) if ws is not None else None,
                    'wind_direction': round(wd) if wd is not None else None,
                    'condition': condition,
                }
    except Exception as e:
        logger.warning(f"SSR live overlay failed: {e}")

    return summary

# A pin-dropped name arrives on the query string, so it is attacker-supplied
# and lands in <title>, the meta description, the OG/Twitter tags and three
# JSON-LD blocks. Jinja escapes HTML but JSON string context is not HTML, so
# whitelist plain text here rather than trusting the template layer to
# neutralise markup. Everything outside letters, digits and this small
# punctuation set is dropped, not encoded. '&' is deliberately out:
# it is the lead character of every HTML entity and no spot name needs it.
CUSTOM_NAME_MAX_LEN = 60
_PLACE_NAME_PUNCT = set(" '-.,()/")


def _sanitize_place_name(raw):
    """Reduce an untrusted ?name= to plain text, or None if nothing survives."""
    if not raw:
        return None
    # Fold tabs/newlines to spaces first so "Pipe\nline" does not become
    # "Pipeline" once the filter drops them.
    cleaned = re.sub(r'\s+', ' ', raw)
    cleaned = ''.join(
        ch for ch in cleaned
        if ch.isprintable() and (ch.isalnum() or ch in _PLACE_NAME_PUNCT)
    )
    # Trim leading/trailing separators, but not brackets -- "Sao Conrado
    # (Rio)" should keep its closing paren.
    cleaned = re.sub(r' +', ' ', cleaned).strip(" '-.,/")
    if not cleaned:
        return None
    return cleaned[:CUSTOM_NAME_MAX_LEN].strip(" '-.,/")


def _custom_location_from_args():
    """Parse ?lat/?lon/?name on "/" into a validated (lat, lon, name).

    Returns None when the params are absent or unusable so the caller falls
    back to the default location. Known coordinates never get here — the
    before_request handler 301s those to /forecast/<slug> first.
    """
    if not request.args.get('lat') or not request.args.get('lon'):
        return None
    lat = request.args.get('lat', type=float)
    lon = request.args.get('lon', type=float)
    if lat is None or lon is None:
        return None
    # NaN/inf fail both comparisons, so this rejects them too.
    if not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
        return None
    name = _sanitize_place_name(request.args.get('name'))
    if not name:
        # Same shape the frontend uses when a pin has no reverse-geocoded name.
        name = f"Location ({lat:.2f}, {lon:.2f})"
    return lat, lon, name


def _render_dashboard(lat, lon, name, canonical_url, location_slug=None,
                      is_custom=False):
    """Shared renderer for index and forecast-by-slug routes."""
    location = LOCATION_BY_SLUG.get(location_slug) if location_slug else None
    location_state = (location or {}).get('state')
    ssr_summary = _get_ssr_summary(lat, lon, location=location)

    # Include state + cardinal facing direction in the title/meta when
    # available so each of the 126 forecast pages has differentiated meta.
    # Skip the suffix when the location name already ends with the state code
    # (e.g. "Manasquan NJ") to avoid "Manasquan NJ, NJ".
    has_state_in_name = (
        location_state and name.upper().endswith(f" {location_state.upper()}")
    )
    state_suffix = "" if (not location_state or has_state_in_name) else f", {location_state}"
    facing = ssr_summary.get('orientation_cardinal')
    facing_phrase = f" {facing}-facing beach. " if facing else " "
    page_title = f"Surf Forecast for {name}{state_suffix} | Free Surf Forecast"
    # Waves, wind, swell and cams are global; tides and buoys are NOAA, so US
    # only. A pin dropped outside NDBC range must not promise tide predictions
    # the page will never be able to show. The buoy lookup is in-memory, so
    # this costs nothing.
    if is_custom and not ssr_summary.get('nearest_buoy_id'):
        coverage_phrase = "Wave height, period, swell direction, wind, and nearby surf cameras."
    else:
        coverage_phrase = "Wave height, period, wind, tides, and live surf cameras."
    meta_description = (
        f"Free 16-day surf forecast for {name}{state_suffix}.{facing_phrase}"
        f"{coverage_phrase} No ads, no sign-up."
    )

    # Display-state for the SSR heading — same dedup logic as the meta string
    location_display_state = "" if has_state_in_name else (location_state or "")

    # Server-rendered "Nearby Spots" list — crawlable internal links to seed
    # PageRank into the long-tail forecast pages. Use ~150km (~93 mi) as
    # a plausible surfer driving radius; 80 km was too tight at many spots.
    # Known spots use the precomputed reciprocal map; an arbitrary lat/lon on
    # the "/" route still needs a live lookup. The min_count padding exists to
    # stop isolated *indexed* pages from emitting zero internal links, but a
    # pin-drop page canonicalises to "/", so it seeds no PageRank and the
    # padding only produces nonsense — a pin at Uluwatu would list Carolina
    # beaches 9,000 miles away. Keep the radius a hard filter there and let
    # the block disappear when nothing is in range.
    nearby_spots = _nearby_for_slug(location_slug) if location_slug else None
    if nearby_spots is None:
        nearby_spots = _find_nearby_spots(
            lat, lon, exclude_slug=location_slug, count=NEARBY_COUNT,
            max_km=NEARBY_MAX_KM,
            min_count=0 if is_custom else NEARBY_MIN_COUNT)

    return render_template(
        'index.html',
        version=APP_VERSION,
        page_title=page_title,
        meta_description=meta_description,
        canonical_url=canonical_url,
        og_title=page_title,
        og_description=meta_description,
        location_name=name,
        location_lat=lat,
        location_lon=lon,
        location_slug=location_slug,
        location_state=location_state,
        location_display_state=location_display_state,
        location_spot_type=(location or {}).get('spot_type'),
        location_optimal_tide=(location or {}).get('optimal_tide'),
        ssr_summary=ssr_summary,
        nearby_spots=nearby_spots,
        locations=LOCATION_BY_SLUG,
    )


# 301 redirect old query-param URLs to /forecast/<slug> when matching a known location
@app.before_request
def redirect_query_params_to_slug():
    if request.path == '/' and request.args.get('lat') and request.args.get('lon'):
        lat = request.args.get('lat', type=float)
        lon = request.args.get('lon', type=float)
        if lat is not None and lon is not None:
            coord_key = (round(lat, 4), round(lon, 4))
            slug = SLUG_BY_COORDS.get(coord_key)
            if slug:
                return redirect(url_for('forecast_by_slug', slug=slug), code=301)


# Route for the main dashboard (default location)
@app.route('/')
def index():
    """Renders the main dashboard page with SEO meta tags.

    The frontend writes ?lat=&lon=&name= into the URL whenever a surfer drops
    a pin outside the curated spot list, and those links get shared, so the
    page has to describe the pinned coordinates rather than Surf City. The
    canonical stays "/" for every variant: pin coordinates are an unbounded
    URL space and crawl budget is already the binding constraint here. A
    noindex header would fight the canonical, so canonical alone.
    """
    canonical_url = 'https://freesurfforecast.com/'
    custom = _custom_location_from_args()
    if custom:
        lat, lon, name = custom
        return _render_dashboard(lat, lon, name, canonical_url, is_custom=True)
    # Look up slug for default location
    default_slug = SLUG_BY_COORDS.get((round(DEFAULT_LAT, 4), round(DEFAULT_LON, 4)))
    return _render_dashboard(DEFAULT_LAT, DEFAULT_LON, 'Surf City, North Carolina',
                             canonical_url, location_slug=default_slug)


@app.route('/ig')
def instagram_landing():
    """Instagram bio-link landing page -- same dashboard as "/".

    Cloudflare Web Analytics does not log query strings, so a
    ?utm_source=instagram link records nothing, and the Referrers panel
    only ever shows "none" for in-app browsers. A distinct path is the
    one signal Cloudflare does report (Top Pages), so Instagram traffic
    gets its own URL. Canonical points at "/" and the response is
    noindex so this does not compete with the homepage in search.
    """
    default_slug = SLUG_BY_COORDS.get((round(DEFAULT_LAT, 4), round(DEFAULT_LON, 4)))
    html = _render_dashboard(
        DEFAULT_LAT, DEFAULT_LON, 'Surf City, North Carolina',
        'https://freesurfforecast.com/', location_slug=default_slug)
    response = Response(html, mimetype='text/html')
    response.headers['X-Robots-Tag'] = 'noindex, follow'
    return response


@app.route('/forecast/<slug>')
def forecast_by_slug(slug):
    """Renders the dashboard for a known location by its URL slug."""
    loc = LOCATION_BY_SLUG.get(slug)
    if not loc:
        # Try to find closest match or 404
        from flask import abort
        abort(404)

    canonical_url = f"https://freesurfforecast.com/forecast/{slug}"
    return _render_dashboard(loc['lat'], loc['lon'], loc['name'], canonical_url, location_slug=slug)


@app.route('/locations')
def locations_index():
    """Renders the locations index page listing all forecast locations."""
    # State code -> full name mapping
    state_map = {
        'AL': 'Alabama', 'CA': 'California', 'CT': 'Connecticut',
        'DE': 'Delaware', 'FL': 'Florida', 'GA': 'Georgia',
        'HI': 'Hawaii', 'IL': 'Illinois', 'MA': 'Massachusetts',
        'MD': 'Maryland', 'ME': 'Maine', 'MI': 'Michigan',
        'MN': 'Minnesota', 'NC': 'North Carolina', 'NH': 'New Hampshire',
        'NJ': 'New Jersey', 'NY': 'New York', 'OH': 'Ohio',
        'OR': 'Oregon', 'PA': 'Pennsylvania', 'PR': 'Puerto Rico',
        'RI': 'Rhode Island', 'SC': 'South Carolina', 'TX': 'Texas',
        'VA': 'Virginia', 'WA': 'Washington', 'WI': 'Wisconsin',
    }

    grouped = {}
    for slug, loc in sorted(LOCATION_BY_SLUG.items(), key=lambda x: x[1]['name']):
        state_code = loc.get('state')
        region = state_map.get(state_code, state_code) if state_code else 'Other'

        if region not in grouped:
            grouped[region] = []
        grouped[region].append({'slug': slug, 'name': loc['name'], 'lat': loc['lat'], 'lon': loc['lon']})

    return render_template(
        'locations.html',
        version=APP_VERSION,
        grouped_locations=grouped,
        total_count=len(LOCATION_BY_SLUG),
    )


@app.route('/about')
def about():
    """Renders the About page."""
    return render_template('about.html')


@app.route('/compare/surfline')
def compare_surfline():
    """Comparison landing page targeting 'free Surfline alternative' queries."""
    return render_template('compare.html')


@app.route('/compare/magicseaweed')
def compare_magicseaweed():
    """Landing page targeting 'MagicSeaweed replacement' queries."""
    return render_template('compare_magicseaweed.html')


@app.route('/embed/<slug>')
def embed_widget(slug):
    """Iframe-embeddable mini forecast card for third-party sites.

    Distribution play: surf shops, schools, and beach-town sites embed the
    card and link back to the full forecast page.
    """
    location = LOCATION_BY_SLUG.get(slug)
    if not location:
        from flask import abort
        abort(404)
    return render_template(
        'embed.html',
        location_name=location['name'],
        location_slug=slug,
        location_lat=location['lat'],
        location_lon=location['lon'],
    )


@app.route('/glossary')
def glossary():
    """Renders the surf/oceanography glossary page (SEO topic-cluster anchor)."""
    return render_template('glossary.html')


@app.route('/faq')
def faq():
    """FAQ page with schema.org FAQPage markup (targets question queries)."""
    return render_template('faq.html')


@app.route('/accuracy')
def accuracy_page():
    """Public forecast-verification report: our forecasts vs NDBC buoys."""
    stats = _get_verification_stats()
    regions = []
    if stats and stats.get('stations'):
        by_region = {}
        for sid, st in stats['stations'].items():
            by_region.setdefault(st.get('region') or 'Other', []).append((sid, st))
        for region in sorted(by_region):
            regions.append((region, sorted(by_region[region],
                                           key=lambda x: x[1].get('name', ''))))
    return render_template('accuracy.html', stats=stats, regions=regions)


@app.route('/learn')
def learn_index():
    """Index of /learn topic-cluster articles."""
    from learn_articles import ARTICLES
    return render_template('learn/index.html', articles=ARTICLES)


@app.route('/learn/<slug>')
def learn_article(slug):
    """Render a /learn article by slug; 404 if not in the curated set."""
    from learn_articles import ARTICLES, ARTICLES_BY_SLUG
    article = ARTICLES_BY_SLUG.get(slug)
    if not article:
        from flask import abort
        abort(404)
    # Pick up to 3 related articles (just next-in-list cycling for now)
    related = [a for a in ARTICLES if a['slug'] != slug][:3]
    return render_template('learn/article.html', article=article, related=related)


@app.route('/regions')
def regions_index():
    """Index of /regions/<slug> landing pages."""
    from region_pages import REGIONS
    return render_template('regions/index.html', regions=REGIONS)


# Fonts for OG images and the Instagram cards. Bundled in fonts/ so the cards
# do not depend on what the host happens to have installed.
#
# They used to be read from /usr/share/fonts only, on the assumption that every
# Debian box ships DejaVu. Render's image did; the self-hosted container that
# took over on 2026-12-01 did not. _load_og_font then fell back to Pillow's
# 10px bitmap default without a word, every card rendered as a dark panel with
# microscopic text, and the 2026-12-02 highlight post went out looking blank.
# The system path stays as a second choice, never as the only one.
_FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts')
_SYSTEM_FONT_DIR = '/usr/share/fonts/truetype/dejavu'
_OG_FONT_FILES = {
    'mono_bold': 'DejaVuSansMono-Bold.ttf',
    'sans_bold': 'DejaVuSans-Bold.ttf',
    'sans':      'DejaVuSans.ttf',
}


class CardFontUnavailable(RuntimeError):
    """No usable TrueType font for a card. Raised instead of falling back:
    a card drawn in Pillow's bitmap default looks blank at Instagram's size,
    and a 500 that stops the post is better than publishing that."""


def _og_font_candidates(kind):
    name = _OG_FONT_FILES[kind]
    return [os.path.join(_FONT_DIR, name), os.path.join(_SYSTEM_FONT_DIR, name)]


def _load_og_font(kind, size):
    from PIL import ImageFont
    errors = []
    for path in _og_font_candidates(kind):
        # Checked first because truetype() given a missing path goes hunting
        # for the bare file name in the system font folders, which makes what
        # actually got loaded depend on the host again.
        if not os.path.isfile(path):
            errors.append(f'{path}: not found')
            continue
        try:
            return ImageFont.truetype(path, size)
        except Exception as e:
            errors.append(f'{path}: {e}')
    msg = f"no TrueType font for '{kind}' ({'; '.join(errors)})"
    logger.error(f'Card font unavailable: {msg}')
    raise CardFontUnavailable(msg)


def _render_og_image(slug, location):
    """Build a 1200x630 OG image PNG for /forecast/<slug>. Pulls live data
    from the forecast cache when warm; otherwise renders a static branded
    card with location + facing direction."""
    from PIL import Image, ImageDraw
    import io

    W, H = 1200, 630
    BG = (10, 10, 10)
    SURFACE = (20, 20, 20)
    BORDER = (42, 42, 42)
    TEXT = (232, 232, 232)
    TEXT_DIM = (136, 136, 136)
    ACCENT = (68, 255, 136)  # status-live green

    img = Image.new('RGB', (W, H), BG)
    draw = ImageDraw.Draw(img)

    # Top + bottom bars
    draw.rectangle([(0, 0), (W, 8)], fill=ACCENT)
    draw.rectangle([(0, H - 60), (W, H)], fill=SURFACE)
    draw.line([(0, H - 60), (W, H - 60)], fill=BORDER)

    # Brand line (top-left, under the accent bar)
    f_brand = _load_og_font('sans_bold', 22)
    draw.text((48, 32), 'Free Surf Forecast', fill=TEXT_DIM, font=f_brand)

    # Location name
    name = (location.get('name') or 'Surf Forecast') if location else 'Surf Forecast'
    state = (location or {}).get('state')
    f_loc = _load_og_font('sans_bold', 60)
    title = name + (f', {state}' if state and not name.upper().endswith(f' {state.upper()}') else '')
    draw.text((48, 90), title, fill=TEXT, font=f_loc)

    # Pull live forecast from cache (cache-only — never blocks)
    live = None
    try:
        lat = location['lat']
        lon = location['lon']
        cache_key = f"forecast:{lat:.4f},{lon:.4f}"
        cached_entry = _cache.get(cache_key)
        if cached_entry and time.time() - cached_entry['time'] < CACHE_TTL:
            forecast_list = cached_entry['data'].get('forecast', [])
            if forecast_list:
                # Find the row nearest to now
                now = datetime.now(timezone.utc)
                best = forecast_list[0]
                for entry in forecast_list:
                    try:
                        t = datetime.fromisoformat(entry.get('time', '').replace('Z', '+00:00'))
                        if t <= now:
                            best = entry
                        else:
                            break
                    except Exception:
                        continue
                live = best
    except Exception:
        live = None

    # Big number stack: Hs / Tp / wind
    f_huge = _load_og_font('mono_bold', 140)
    f_label = _load_og_font('sans', 22)
    f_value = _load_og_font('mono_bold', 56)

    if live and live.get('wave_height') is not None:
        # Big wave-height number
        ft = live['wave_height'] * 3.28084
        ht_text = f"{ft:.1f}"
        draw.text((48, 220), ht_text, fill=ACCENT, font=f_huge)
        # "ft" suffix smaller
        f_unit = _load_og_font('sans_bold', 50)
        # Measure ht_text width to place "ft" beside it
        try:
            bbox = draw.textbbox((48, 220), ht_text, font=f_huge)
            x_after = bbox[2] + 16
        except Exception:
            x_after = 48 + 320
        draw.text((x_after, 312), 'ft', fill=TEXT_DIM, font=f_unit)

        # Period column
        period_x = 700
        draw.text((period_x, 240), 'PERIOD', fill=TEXT_DIM, font=f_label)
        per_text = f"{round(live['wave_period'])}s" if live.get('wave_period') is not None else '—'
        draw.text((period_x, 268), per_text, fill=TEXT, font=f_value)

        # Wind column
        wind_x = 940
        draw.text((wind_x, 240), 'WIND', fill=TEXT_DIM, font=f_label)
        if live.get('wind_speed') is not None:
            mph = round(live['wind_speed'] * 0.621371)
            wind_text = f"{mph}mph"
        else:
            wind_text = '—'
        draw.text((wind_x, 268), wind_text, fill=TEXT, font=f_value)

        # Condition row below
        from urllib.parse import quote  # noqa: F401 (used in tests)
        wp = live.get('wave_period') or 0
        cond_label = 'Flat'
        if live.get('wave_height') is not None and wp:
            if live['wave_height'] < 1:
                cond_label = 'Flat'
            elif wp >= 12:
                cond_label = 'Ground swell'
            elif wp >= 9:
                cond_label = 'Medium-period swell'
            else:
                cond_label = 'Wind swell'
        f_cond = _load_og_font('sans_bold', 28)
        draw.text((48, 440), cond_label.upper(), fill=ACCENT, font=f_cond)
    else:
        # Static fallback — show facing direction + a tagline. Still
        # location-specific, never empty.
        f_facing = _load_og_font('sans_bold', 40)
        try:
            orientation = compute_beach_facing_direction(location['lat'], location['lon'])
        except Exception:
            orientation = None
        if orientation and orientation.get('beach_facing_direction') is not None:
            deg = orientation['beach_facing_direction']
            face_text = f"{_deg_to_cardinal(deg)}-facing beach ({round(deg)}°)"
            draw.text((48, 240), face_text, fill=TEXT, font=f_facing)
        f_tagline = _load_og_font('sans', 30)
        draw.text((48, 330), 'Free 16-day surf forecast. No ads, no sign-up.', fill=TEXT_DIM, font=f_tagline)

    # Footer
    f_foot = _load_og_font('sans', 20)
    draw.text((48, H - 42), 'freesurfforecast.com', fill=TEXT_DIM, font=f_foot)
    if location:
        coords = f"{location['lat']:.3f}, {location['lon']:.3f}"
        try:
            bbox = draw.textbbox((0, 0), coords, font=f_foot)
            text_w = bbox[2] - bbox[0]
        except Exception:
            text_w = len(coords) * 11
        draw.text((W - 48 - text_w, H - 42), coords, fill=TEXT_DIM, font=f_foot)

    buf = io.BytesIO()
    img.save(buf, format='PNG', optimize=True)
    return buf.getvalue()


def _render_accuracy_og():
    """1200x630 OG card for /accuracy, carrying the live headline numbers.

    A shared accuracy link is the whole pitch -- "we score ourselves against
    NOAA buoys and here is the miss" -- so the preview image has to state the
    numbers rather than show generic branding.
    """
    from PIL import Image, ImageDraw
    import io as _io

    W, H = 1200, 630
    BG = (10, 10, 10)
    SURFACE = (20, 20, 20)
    BORDER = (42, 42, 42)
    TEXT = (232, 232, 232)
    TEXT_DIM = (136, 136, 136)
    ACCENT = (68, 255, 136)

    stats = _get_verification_stats() or {}
    overall = ((stats.get('overall') or {}).get('all') or {})
    n_pairs = overall.get('n') or stats.get('n_pairs') or 0
    mae_m = overall.get('mae_m')
    mae_ft = f'{mae_m * 3.28084:.1f} ft' if mae_m else '--'
    n_stations = len(stats.get('stations') or {})

    img = Image.new('RGB', (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, 0), (W, 8)], fill=ACCENT)

    pad = 64
    f_brand = _load_og_font('sans_bold', 24)
    f_head = _load_og_font('sans_bold', 60)
    f_sub = _load_og_font('sans', 28)
    f_stat = _load_og_font('mono_bold', 72)
    f_label = _load_og_font('sans', 24)
    f_foot = _load_og_font('sans_bold', 26)

    draw.text((pad, 44), 'FREE SURF FORECAST', fill=TEXT_DIM, font=f_brand)
    draw.text((pad, 96), 'The surf forecast', fill=TEXT, font=f_head)
    draw.text((pad, 166), 'that grades itself', fill=ACCENT, font=f_head)
    draw.text((pad, 254),
              'Every forecast scored against NOAA buoy observations.',
              fill=TEXT_DIM, font=f_sub)

    # Three stat tiles
    tiles = [
        (f'{n_pairs:,}', 'forecasts scored'),
        (mae_ft, 'average miss'),
        (str(n_stations), 'buoys, every region'),
    ]
    tile_w = (W - 2 * pad - 40) // 3
    ty = 330
    for i, (value, label) in enumerate(tiles):
        tx = pad + i * (tile_w + 20)
        draw.rectangle([(tx, ty), (tx + tile_w, ty + 180)],
                       fill=SURFACE, outline=BORDER)
        # Shrink the value if it would overflow its tile.
        f_val = f_stat
        for size in range(72, 32, -4):
            f_val = _load_og_font('mono_bold', size)
            if draw.textlength(value, font=f_val) <= tile_w - 40:
                break
        draw.text((tx + 24, ty + 34), value, fill=ACCENT, font=f_val)
        draw.text((tx + 24, ty + 128), label, fill=TEXT_DIM, font=f_label)

    draw.text((pad, H - 62), 'freesurfforecast.com/accuracy',
              fill=TEXT, font=f_foot)
    rolling = 'Rolling 30-day window, updated every 6 hours'
    draw.text((W - pad - draw.textlength(rolling, font=f_label), H - 58),
              rolling, fill=TEXT_DIM, font=f_label)

    buf = _io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


@app.route('/og/accuracy.png')
def og_accuracy_image():
    """OG preview image for /accuracy, rendered from the live stats."""
    try:
        png_bytes = _render_accuracy_og()
    except Exception as e:
        logger.error(f"Accuracy OG render failed: {e}")
        from flask import abort
        abort(500)
    resp = Response(png_bytes, mimetype='image/png')
    resp.headers['Cache-Control'] = 'public, max-age=3600'
    return resp


@app.route('/og/<slug>.png')
def og_image(slug):
    """Return a 1200x630 PNG OG image for the given forecast slug."""
    location = LOCATION_BY_SLUG.get(slug)
    if not location:
        from flask import abort
        abort(404)
    try:
        png_bytes = _render_og_image(slug, location)
    except Exception as e:
        logger.error(f"OG image render failed for {slug}: {e}")
        from flask import abort
        abort(500)
    resp = Response(png_bytes, mimetype='image/png')
    # Cache aggressively — forecast hour changes every hour anyway
    resp.headers['Cache-Control'] = 'public, max-age=3600'
    return resp


def _resolve_region_spots(region):
    """Resolve a region dict to its location list. Prefers the explicit
    slug_list; falls back to state_filter for single-state regions."""
    spots = []
    if region.get('slug_list'):
        for s in region['slug_list']:
            loc = LOCATION_BY_SLUG.get(s)
            if loc:
                spots.append(loc)
    elif region.get('state_filter'):
        spots = [loc for loc in LOCATION_BY_SLUG.values()
                 if loc.get('state') == region['state_filter']]
        spots.sort(key=lambda x: x['lat'])
    return spots


@app.route('/regions/<slug>')
def region_page(slug):
    """Render one /regions/<slug> landing page with its spot roster."""
    from region_pages import REGIONS_BY_SLUG
    region = REGIONS_BY_SLUG.get(slug)
    if not region:
        from flask import abort
        abort(404)
    return render_template('regions/page.html', region=region,
                           spots=_resolve_region_spots(region))


# --- Social content pipeline -------------------------------------------
# /social/daily/<region>.png renders an Instagram-ready (1080x1350 portrait)
# regional report card from live data; /api/social-card/<region> returns the
# matching caption + metadata. scripts/instagram_publish.py consumes both —
# in dry-run mode for a manual weekly scheduling routine, or fully automated
# via the Instagram Graph API once credentials are configured.

SOCIAL_HASHTAGS = {
    'outer-banks': '#obx #outerbanks #obxsurf #hatteras',
    'north-carolina-coast': '#ncsurf #wrightsvillebeach #surfcitync',
    'virginia-coast': '#virginiabeach #vbsurf',
    'jersey-shore': '#jerseyshore #njsurf #newjerseysurf',
    'long-island': '#longislandsurf #montauk #nysurf',
    'florida-space-coast': '#floridasurf #spacecoast #cocoabeach',
    'southern-california': '#socalsurf #californiasurf #sandiegosurf',
    'northern-california': '#norcalsurf #santacruz #coldwatersurf',
    'oregon-coast': '#oregonsurf #pnwsurf #coldwatersurf',
    'hawaii-north-shore': '#northshore #pipeline #hawaiisurf #oahu',
    'delmarva': '#ocmd #oceancitymd #delawaresurf',
    'south-carolina-georgia': '#follybeach #charlestonsurf #scsurf',
    'new-england': '#newenglandsurf #risurf #coldwatersurf',
    'gulf-coast': '#texassurf #galveston #gulfsurf',
    'great-lakes': '#greatlakessurfing #lakesurfing #lakemichigan #freshwatersurf',
    'puerto-rico': '#rincon #puertoricosurf #aguadilla #caribbeansurf',
}
SOCIAL_BASE_HASHTAGS = '#surf #surfing #surfforecast #surfreport'


SOCIAL_ENGAGEMENT_LINES = [
    "Surfing {spot} today? Tell us what it is actually doing.",
    "Which break should we add next? Drop it below.",
    "Save this if you are checking {region} this week.",
    "Tag whoever you would call for this one.",
    "Does this match what you are seeing? Corrections welcome.",
    "Which spot do you want scored next? Comment it.",
]


def _social_engagement_line(region, top):
    """One rotating call to action for the daily regional caption.

    Rotates on day-of-year so consecutive posts differ, and so the two cards
    that go out on a given day (east group and west group) never carry the
    same ask.
    """
    idx = datetime.now(timezone.utc).timetuple().tm_yday % len(SOCIAL_ENGAGEMENT_LINES)
    spot = (top[0]['name'] if top else region.get('short_title', 'out there'))
    return SOCIAL_ENGAGEMENT_LINES[idx].format(
        spot=spot, region=region.get('short_title', 'your coast'))


def _simple_surf_score(entry):
    """Rough server-side ranking for the social card. This is NOT the
    dashboard's session score (that lives in JS with tide and orientation
    inputs) — just a size/period/wind heuristic to order spots."""
    wh = entry.get('wave_height') or 0    # meters
    wp = entry.get('wave_period') or 0    # seconds
    ws = entry.get('wind_speed') or 0     # km/h
    score = wh * 3.28084 * 10             # ~10 points per foot of face
    score *= 1.0 + max(0.0, wp - 8.0) * 0.06
    if ws > 30:
        score *= 0.6
    elif ws > 20:
        score *= 0.8
    return round(score, 1)


def _current_forecast_row(forecast_list):
    """Return the forecast row nearest to (but not after) now."""
    now = datetime.now(timezone.utc)
    current = None
    for entry in forecast_list:
        try:
            t = datetime.fromisoformat(entry.get('time', '').replace('Z', '+00:00'))
        except (ValueError, AttributeError):
            continue
        if t <= now:
            current = entry
        else:
            break
    return current or (forecast_list[0] if forecast_list else None)


def _social_card_data(region_slug):
    """Build the data behind a regional social card: top 3 spots right now
    by the simple score, with display strings and a ready-to-post caption."""
    from region_pages import REGIONS_BY_SLUG
    region = REGIONS_BY_SLUG.get(region_slug)
    if not region:
        return None
    spots = _resolve_region_spots(region)[:6]  # cap upstream fetches

    def fetch_spot(loc):
        lat, lon = float(loc['lat']), float(loc['lon'])
        cache_key = f"forecast:{lat:.4f},{lon:.4f}"
        data = cached(cache_key, lambda: get_point_weather_data(lat, lon))
        if not data:
            return None
        cur = _current_forecast_row(data.get('forecast') or [])
        if not cur or cur.get('wave_height') is None:
            return None
        return {'loc': loc, 'entry': cur}

    from concurrent.futures import ThreadPoolExecutor
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(fetch_spot, spots):
            if result:
                rows.append(result)
    if not rows:
        return None

    rows.sort(key=lambda r: _simple_surf_score(r['entry']), reverse=True)
    top = []
    for r in rows[:3]:
        e = r['entry']
        wh_ft = round((e.get('wave_height') or 0) * 3.28084, 1)
        wp = round(e.get('wave_period') or 0)
        ws_mph = round((e.get('wind_speed') or 0) * 0.621371)
        wd = _deg_to_cardinal(e['wind_direction']) if e.get('wind_direction') is not None else ''
        if wp >= 12:
            cond = 'Ground swell'
        elif wp >= 9:
            cond = 'Mid-period swell'
        else:
            cond = 'Wind swell'
        top.append({
            'name': r['loc']['name'],
            'slug': r['loc'].get('slug'),
            'height_ft': wh_ft,
            'period_s': wp,
            'wind_mph': ws_mph,
            'wind_dir': wd,
            'condition': cond,
            'score': _simple_surf_score(e),
        })

    # The verified 30-day error is the one claim no other free surf site
    # makes, so it rides along on every card and caption.
    accuracy_mae_ft = None
    try:
        vstats = _get_verification_stats()
        # The same publication guards as the weekly accuracy card. This card
        # states the identical number off the identical file and posts daily,
        # so guarding only the weekly one would guard the claim on the surface
        # that publishes least. Dropping the line costs a sentence; stating a
        # stale or thin number costs the claim.
        blocked, _scored = _accuracy_claim_block(vstats)
        if blocked:
            logger.warning(f"Social card accuracy line dropped: {blocked}")
        else:
            accuracy_mae_ft = round(vstats['overall']['all']['mae_m'] * 3.28084, 1)
    except Exception as e:
        logger.warning(f"Social card accuracy lookup failed: {e}")

    date_str = datetime.now(timezone.utc).strftime('%a %b %-d')
    lines = [f"{region['short_title']} surf check - {date_str}", '']
    for t in top:
        wind = f"{t['wind_mph']}mph {t['wind_dir']}".strip()
        lines.append(f"{t['name']}: {t['height_ft']}ft @ {t['period_s']}s, {wind} wind")
    lines.append('')
    lines.append('Full 16-day forecasts, buoys, tides and cams - free, no account.')
    if accuracy_mae_ft:
        lines.append(f'We grade every forecast against NOAA buoys: '
                     f'{accuracy_mae_ft}ft average error over the last 30 days.')
    lines.append('Link in bio or freesurfforecast.com')
    lines.append('')
    # An ask, rotated so the feed does not repeat one line every day. Instagram
    # weights comments and saves far above passive views, and every other line
    # in this caption is a statement -- nothing in it gave anyone a reason to
    # reply. Keyed to the date so a given day's east and west cards do not
    # both ask the same thing.
    lines.append(_social_engagement_line(region, top))
    lines.append('')
    lines.append(f"{SOCIAL_BASE_HASHTAGS} {SOCIAL_HASHTAGS.get(region_slug, '')}".strip())

    return {
        'region_slug': region_slug,
        'region_title': region['short_title'],
        'date': date_str,
        'top': top,
        'accuracy_mae_ft': accuracy_mae_ft,
        'caption': '\n'.join(lines),
    }


def _fit_card_title(draw, text, max_width, max_size=58, min_size=38, lines=None):
    """Pick the largest title font that fits max_width, wrapping to two lines
    only when even min_size overflows. Long region names ("South Carolina &
    Georgia Surf Check") ran off the 1080px canvas at the old fixed size.

    Pass `lines` when the break is deliberate rather than something to solve
    for (the accuracy headline is written as two lines): the widest of them
    then drives one shared size, so the two lines never render at different
    sizes. `text` is ignored in that case.
    """
    if lines:
        # Floor well below min_size: a headline three sizes too small still
        # reads, a headline running off the canvas does not.
        for size in range(max_size, 11, -2):
            font = _load_og_font('sans_bold', size)
            if max(draw.textlength(ln, font=font) for ln in lines) <= max_width:
                return font, size, list(lines)
        return _load_og_font('sans_bold', 12), 12, list(lines)
    for size in range(max_size, min_size - 1, -2):
        font = _load_og_font('sans_bold', size)
        if draw.textlength(text, font=font) <= max_width:
            return font, size, [text]
    font = _load_og_font('sans_bold', min_size)
    words = text.split()
    best = None
    for i in range(1, len(words)):
        pair = [' '.join(words[:i]), ' '.join(words[i:])]
        widest = max(draw.textlength(line, font=font) for line in pair)
        if best is None or widest < best[0]:
            best = (widest, pair)
    return font, min_size, (best[1] if best else [text])


# Instagram draws its own chrome over a story: the progress bar, avatar, account
# name and timestamp run across the top, and the reply bar across the bottom.
# Anything placed under them is unreadable -- the brand strip sat behind the
# account name and the footer sat behind "Say something...".
#
# Measured off a posted story rather than taken from a spec sheet: the top chrome
# covers canvas y 11-91 and the reply bar y 1847-1920. These insets leave better
# than double that clearance on both ends, which is as much as can be given up
# before the content blocks stop fitting. The feed card is unaffected.
STORY_SAFE_TOP = 200
STORY_SAFE_BOTTOM = 220


def _render_social_card(data, fmt='PNG', story=False):
    """Render the Instagram card: 1080x1350 (4:5 feed) or 1080x1920 (9:16 story).

    fmt is 'PNG' or 'JPEG'. Instagram's content-publishing API accepts JPEG
    only, so the posting pipeline pulls the .jpg variants.

    Stories carry no caption, so the story layout has to say on its own what
    the feed caption would have said -- hence the call-to-action band that the
    feed card does without.
    """
    from PIL import Image, ImageDraw
    import io

    W, H = 1080, (1920 if story else 1350)
    BG = (10, 10, 10)
    SURFACE = (20, 20, 20)
    BORDER = (42, 42, 42)
    TEXT = (232, 232, 232)
    TEXT_DIM = (136, 136, 136)
    ACCENT = (68, 255, 136)
    COND_COLORS = {
        'Ground swell': (68, 255, 136),
        'Mid-period swell': (90, 169, 255),
        'Wind swell': (255, 206, 86),
    }

    img = Image.new('RGB', (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, 0), (W, 10)], fill=ACCENT)

    pad = 64
    f_brand = _load_og_font('sans_bold', 28)
    f_date = _load_og_font('sans', 28)
    f_spot = _load_og_font('sans_bold', 40)
    f_huge = _load_og_font('mono_bold', 110)
    f_unit = _load_og_font('sans', 34)
    f_meta = _load_og_font('sans', 32)
    f_cond = _load_og_font('sans_bold', 28)
    f_foot = _load_og_font('sans_bold', 30)

    top = STORY_SAFE_TOP if story else 0
    draw.text((pad, top + 52), 'FREE SURF FORECAST', fill=TEXT_DIM, font=f_brand)
    date_w = draw.textlength(data['date'], font=f_date)
    draw.text((W - pad - date_w, top + 52), data['date'], fill=TEXT_DIM, font=f_date)

    title = f"{data['region_title']} Surf Check"
    f_title, title_size, title_lines = _fit_card_title(draw, title, W - 2 * pad)
    title_y = top + 120
    line_h = title_size + 6
    for i, line in enumerate(title_lines):
        draw.text((pad, title_y + i * line_h), line, fill=TEXT, font=f_title)
    sub_y = title_y + len(title_lines) * line_h + 16
    draw.text((pad, sub_y), "TODAY'S TOP SPOTS", fill=ACCENT, font=f_brand)

    # Center the row block between the header and footer
    accuracy_ft = data.get('accuracy_mae_ft')
    if story:
        foot_h = 90 if accuracy_ft else 40
    else:
        foot_h = 118 if accuracy_ft else 90
    # row_h is the pitch between cards; the card box itself stays 270 tall in
    # both layouts, so the taller story canvas spreads the cards out rather
    # than stretching each one around the same fixed-position content. 350, not
    # the original 430: once the safe margins are reserved the story has barely
    # more usable height than the feed, and at 430 the third card ran under the
    # call-to-action band.
    row_h = 350 if story else 300
    box_h = 270
    cta_h = 150 if story else 0
    # foot_top, not H - foot_h: on a story the footer band has to clear the
    # reply bar, so everything below the rows is measured from there.
    foot_top = H - (STORY_SAFE_BOTTOM if story else 0) - foot_h
    block_top, block_bottom = sub_y + 70, foot_top - cta_h
    total = (len(data['top']) - 1) * row_h + box_h
    y = block_top + max(0, (block_bottom - block_top - total) // 2)
    for i, t in enumerate(data['top']):
        draw.rectangle([(pad - 20, y), (W - pad + 20, y + box_h)],
                       fill=SURFACE, outline=BORDER)
        draw.text((pad, y + 24), f"{i + 1}.  {t['name']}", fill=TEXT, font=f_spot)
        # Big height number + unit
        num = f"{t['height_ft']:.1f}"
        draw.text((pad, y + 90), num, fill=ACCENT, font=f_huge)
        num_w = draw.textlength(num, font=f_huge)
        draw.text((pad + num_w + 12, y + 156), 'ft', fill=TEXT_DIM, font=f_unit)
        # Period + wind on the right
        rx = W - pad - 20
        meta1 = f"{t['period_s']}s period"
        wind = f"{t['wind_mph']}mph {t['wind_dir']}".strip()
        meta2 = f"{wind} wind"
        draw.text((rx - draw.textlength(meta1, font=f_meta), y + 104), meta1, fill=TEXT, font=f_meta)
        draw.text((rx - draw.textlength(meta2, font=f_meta), y + 152), meta2, fill=TEXT, font=f_meta)
        cond_color = COND_COLORS.get(t['condition'], TEXT_DIM)
        draw.text((rx - draw.textlength(t['condition'], font=f_cond), y + 208),
                  t['condition'], fill=cond_color, font=f_cond)
        y += row_h

    if story:
        # No caption on a story, so the URL has to carry the ask itself.
        f_cta = _load_og_font('sans_bold', 46)
        f_cta_sub = _load_og_font('sans', 30)
        cta_y = foot_top - cta_h + 16
        cta = 'freesurfforecast.com'
        draw.text(((W - draw.textlength(cta, font=f_cta)) / 2, cta_y),
                  cta, fill=ACCENT, font=f_cta)
        # The API cannot attach a link sticker to a story, so the only route
        # off the image is the profile link -- say so explicitly.
        sub = 'Link in bio - 16-day forecasts, buoys, tides, cams. Free.'
        draw.text(((W - draw.textlength(sub, font=f_cta_sub)) / 2, cta_y + 62),
                  sub, fill=TEXT_DIM, font=f_cta_sub)

    # Footer. The band still bleeds to the bottom edge so there is no seam
    # under Instagram's overlay, but its text stays above the reserved strip.
    draw.rectangle([(0, foot_top), (W, H)], fill=SURFACE)
    draw.line([(0, foot_top), (W, foot_top)], fill=BORDER)
    if not story:
        foot = 'freesurfforecast.com  -  free 16-day forecasts, no account'
        foot_w = draw.textlength(foot, font=f_foot)
        draw.text(((W - foot_w) / 2, foot_top + 22), foot, fill=TEXT, font=f_foot)
    if accuracy_ft:
        f_acc = _load_og_font('sans', 26)
        acc = f'Graded against NOAA buoys - {accuracy_ft}ft average error, 30 days'
        acc_w = draw.textlength(acc, font=f_acc)
        acc_y = foot_top + (34 if story else 68)
        draw.text(((W - acc_w) / 2, acc_y), acc, fill=TEXT_DIM, font=f_acc)

    buf = io.BytesIO()
    if fmt == 'JPEG':
        img.save(buf, format='JPEG', quality=90, optimize=True, progressive=True)
    else:
        img.save(buf, format='PNG')
    return buf.getvalue()


def _serve_social_card(region_slug, fmt, story=False):
    """Shared body for the feed and story card routes."""
    from region_pages import REGIONS_BY_SLUG
    from flask import abort
    if region_slug not in REGIONS_BY_SLUG:
        abort(404)
    data = cached(f"social:{region_slug}", lambda: _social_card_data(region_slug), ttl=3600)
    if not data:
        abort(503)
    try:
        img_bytes = _render_social_card(data, fmt=fmt, story=story)
    except Exception as e:
        logger.error(f"Social card render failed for {region_slug}: {e}")
        abort(500)
    mime = 'image/jpeg' if fmt == 'JPEG' else 'image/png'
    resp = Response(img_bytes, mimetype=mime)
    resp.headers['Cache-Control'] = 'public, max-age=1800'
    return resp


@app.route('/social/daily/<region_slug>.png')
def social_card_png(region_slug):
    """Regional report card (1080x1350 PNG, live data)."""
    return _serve_social_card(region_slug, 'PNG')


@app.route('/social/daily/<region_slug>.jpg')
def social_card_jpg(region_slug):
    """Same card as JPEG. Instagram's content-publishing API rejects PNG,
    so this is the variant the posting pipeline hands to the Graph API."""
    return _serve_social_card(region_slug, 'JPEG')


@app.route('/social/story/<region_slug>.jpg')
def social_story_jpg(region_slug):
    """1080x1920 (9:16) variant for Instagram Stories."""
    return _serve_social_card(region_slug, 'JPEG', story=True)


@app.route('/social/story/<region_slug>.png')
def social_story_png(region_slug):
    """PNG story variant, for previewing the layout."""
    return _serve_social_card(region_slug, 'PNG', story=True)


@app.route('/api/social-card/<region_slug>')
def social_card_meta(region_slug):
    """Caption + spot metadata matching /social/daily/<region>.png."""
    from region_pages import REGIONS_BY_SLUG
    if region_slug not in REGIONS_BY_SLUG:
        return jsonify({'error': 'unknown region'}), 404
    data = cached(f"social:{region_slug}", lambda: _social_card_data(region_slug), ttl=3600)
    if not data:
        return jsonify({'error': 'no forecast data available'}), 503
    return jsonify({
        'region': data['region_slug'],
        'date': data['date'],
        'caption': data['caption'],
        'image_url': f"https://freesurfforecast.com/social/daily/{region_slug}.jpg",
        'image_url_png': f"https://freesurfforecast.com/social/daily/{region_slug}.png",
        'story_image_url': f"https://freesurfforecast.com/social/story/{region_slug}.jpg",
        'accuracy_mae_ft': data.get('accuracy_mae_ft'),
        'spots': data['top'],
    })


# --- Weekly forecast-accuracy card -------------------------------------
# Same shape as the daily regional card, but the subject is our own
# verification record: /social/accuracy.jpg renders the image and
# /api/social-card/accuracy returns the caption.
#
# A card that states a measured error figure is a public claim, so the guards
# below all have to hold before one is published. Skipping a week costs
# nothing; posting a stale or thin number costs the only thing this card is
# for. The routes are deliberately absent from the sitemap and unlinked from
# any page -- the site is crawl-budget constrained and discoverable URLs that
# serve no searcher actively hurt it.
ACCURACY_CARD_MAX_AGE_H = 48       # pipeline runs every 6h; older means it stopped
ACCURACY_CARD_MIN_PAIRS = 1000     # under this the mean is noise, not a claim
ACCURACY_CARD_MIN_STATIONS = 5     # a national figure needs more than one coast
ACCURACY_SPOTLIGHT_MIN_N = 200     # the per-buoy line needs its own usable sample
# Lead bins in display order, as (stats key, card label).
ACCURACY_CARD_BINS = [('0-24', '0-24h'), ('24-48', '24-48h'), ('48-72', '48-72h')]
ACCURACY_HASHTAGS = '#forecastaccuracy #surfscience #ndbc #waveforecast'


# Why the last build refused, so /api/social-card/accuracy can say so in its
# 503 body -- the posting workflow prints that line and it is the only place
# a skipped week is visible without going to the server logs.
_ACCURACY_CARD_LAST_SKIP = None


def _accuracy_card_skip(reason):
    """Log a tripped publication guard, remember it, and return None."""
    global _ACCURACY_CARD_LAST_SKIP
    _ACCURACY_CARD_LAST_SKIP = reason
    logger.warning(f"Accuracy card skipped: {reason}")
    return None


def _accuracy_claim_block(stats):
    """Why the measured-error figure must not be published right now, or None
    when it may be. Returns (reason, scored_stations).

    The weekly accuracy card and the daily regional card quote the same number
    out of the same stats.json, so they have to agree about when that number is
    publishable -- a guard that covers only one of the two surfaces is not a
    guard on the claim, and the daily card is the one that posts every day.
    """
    if not stats:
        return 'verification stats unavailable', {}

    generated = stats.get('generated')
    try:
        gen_dt = datetime.fromisoformat(str(generated).replace('Z', '+00:00'))
        if gen_dt.tzinfo is None:
            gen_dt = gen_dt.replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return f'unparseable generated timestamp {generated!r}', {}
    age_h = (datetime.now(timezone.utc) - gen_dt).total_seconds() / 3600.0
    if age_h < -1:
        # A stamp in the future is a broken clock or a broken writer -- the
        # same class of failure the age check exists to catch. Accepting it
        # would leave the guard permanently blind instead of tripping it.
        return (f'generated timestamp {generated} is {-age_h:.1f}h in the '
                f'future'), {}
    if age_h > ACCURACY_CARD_MAX_AGE_H:
        # The app serves the last good stats.json for up to a week, so old
        # numbers reach this point looking perfectly healthy.
        return (f'stats are {age_h:.1f}h old (max {ACCURACY_CARD_MAX_AGE_H}h), '
                f'generated {generated}'), {}

    overall = ((stats.get('overall') or {}).get('all') or {})
    if overall.get('mae_m') is None:
        return 'overall mae_m missing from the stats', {}

    n_pairs = overall.get('n') or stats.get('n_pairs') or 0
    if n_pairs < ACCURACY_CARD_MIN_PAIRS:
        return (f'only {n_pairs} scored pairs '
                f'(need {ACCURACY_CARD_MIN_PAIRS})'), {}

    scored = {sid: st for sid, st in (stats.get('stations') or {}).items()
              if isinstance(st, dict) and (st.get('all') or {}).get('n')}
    if len(scored) < ACCURACY_CARD_MIN_STATIONS:
        return (f'only {len(scored)} stations have scored pairs '
                f'(need {ACCURACY_CARD_MIN_STATIONS})'), scored
    return None, scored


def _accuracy_card_data():
    """Data + caption for the weekly accuracy card, or None when a guard trips.

    None is a normal answer ("not this week"), not an error -- callers turn it
    into a 503. Each refusal logs which guard failed, because a silently
    skipped weekly post is otherwise invisible until someone notices the feed
    has gone quiet.
    """
    try:
        return _accuracy_card_build()
    except Exception as e:
        # A stats file in a shape compute_stats cannot produce (a null bins
        # object, a station that is a string) is still a reason to skip a week
        # rather than a 500: the posting script reads a 500 as "the site is
        # broken", retries it three times and paints the run red over data no
        # retry can fix.
        logger.exception('Accuracy card build failed')
        return _accuracy_card_skip(f'stats have an unusable shape: {e}')


def _accuracy_card_build():
    """Body of _accuracy_card_data; see there for why it is wrapped."""
    stats = _get_verification_stats()
    blocked, scored = _accuracy_claim_block(stats)
    if blocked:
        return _accuracy_card_skip(blocked)

    generated = stats.get('generated')
    overall = ((stats.get('overall') or {}).get('all') or {})
    mae_m = overall.get('mae_m')
    n_pairs = overall.get('n') or stats.get('n_pairs') or 0

    bins = []
    for key, label in ACCURACY_CARD_BINS:
        b = ((stats.get('overall') or {}).get('bins') or {}).get(key) or {}
        if b.get('mae_m') is None:
            continue
        bins.append({'label': label,
                     'mae_ft': round(b['mae_m'] * 3.28084, 1),
                     'n': b.get('n') or 0})

    # Rotate the spotlight buoy by ISO week so the weekly post is not
    # byte-identical every week. The pick is a pure function of the week and
    # the eligible list, so caption and image always agree within a build --
    # but the list is recomputed from a stats file that refreshes every 6h, so
    # a station ageing out of the window mid-week can move the pick on the
    # next cache miss. That is fine for a once-a-week post and is why the
    # caption never promises a particular buoy.
    spotlight = None
    eligible = sorted(sid for sid, st in scored.items()
                      if (st['all'].get('n') or 0) >= ACCURACY_SPOTLIGHT_MIN_N
                      and st['all'].get('mae_m') is not None)
    if eligible:
        sid = eligible[datetime.now(timezone.utc).isocalendar()[1] % len(eligible)]
        st = scored[sid]
        spotlight = {
            'id': sid,
            'name': st.get('name') or sid,
            'region': st.get('region') or '',
            'n': st['all'].get('n') or 0,
            'mae_ft': round(st['all']['mae_m'] * 3.28084, 1),
        }

    window_days = stats.get('window_days') or 30
    mae_ft = round(mae_m * 3.28084, 1)
    date_str = datetime.now(timezone.utc).strftime('%b %-d')

    # Not "week of": the numbers are a rolling window ending today, so a week
    # label would describe a period the figures are not scoped to.
    lines = [f'How accurate is a free surf forecast? Here is the receipt, '
             f'{date_str}.', '']
    lines.append(f'Average miss: {mae_ft:.1f} ft across {n_pairs:,} scored '
                 f'forecasts over a rolling {window_days} days.')
    if bins:
        lines.append('By lead time: ' + ', '.join(
            f"{b['mae_ft']:.1f} ft at {b['label']}" for b in bins) + '.')
    lines.append('')
    lines.append(f'Method: every few hours we snapshot our own wave-height '
                 f'forecast at {len(scored)} NDBC buoy positions, then score it '
                 f'against the wave height those buoys actually measured. Every '
                 f'pair counts, including the ones we got wrong.')
    if spotlight:
        region = f" ({spotlight['region']})" if spotlight['region'] else ''
        lines.append('')
        lines.append(f"Buoy of the week: {spotlight['name']}{region} - "
                     f"{spotlight['mae_ft']:.1f} ft average miss over "
                     f"{spotlight['n']:,} scored forecasts.")
    lines.append('')
    lines.append('Verification is United States only: the NDBC buoys we score '
                 'against sit in US waters. The wave, wind and swell forecasts '
                 'on the site are global.')
    lines.append('')
    lines.append('Every station, every number, and a downloadable CSV: '
                 'freesurfforecast.com/accuracy')
    lines.append('')
    lines.append(f'{SOCIAL_BASE_HASHTAGS} {ACCURACY_HASHTAGS}')

    return {
        'kind': 'accuracy',
        'date': date_str,
        'generated': generated,
        'window_days': window_days,
        'n_pairs': n_pairs,
        'mae_ft': mae_ft,
        # "or 0.0" normalises -0.0, which a tiny negative bias rounds to.
        'bias_ft': round((overall.get('bias_m') or 0.0) * 3.28084, 2) or 0.0,
        'rmse_ft': (round(overall['rmse_m'] * 3.28084, 1)
                    if overall.get('rmse_m') is not None else None),
        'n_stations': len(scored),
        'bins': bins,
        'spotlight': spotlight,
        'caption': '\n'.join(lines),
        'image_url': 'https://freesurfforecast.com/social/accuracy.jpg',
        'image_url_png': 'https://freesurfforecast.com/social/accuracy.png',
        'story_image_url': 'https://freesurfforecast.com/social/accuracy-story.jpg',
    }


def _render_accuracy_card(data, fmt='PNG', story=False):
    """Render the weekly accuracy card: 1080x1350 (feed) or 1080x1920 (story).

    Same palette and canvas as _render_social_card. Every string is measured
    before it is drawn and shrunk to fit -- this card exists to state numbers,
    so a clipped one is worse than a small one, and the inputs range from
    "0.5 ft" to "1,284,336" to "Long Island (30nm S of Islip), NY".
    """
    from PIL import Image, ImageDraw
    import io

    W, H = 1080, (1920 if story else 1350)
    BG = (10, 10, 10)
    SURFACE = (20, 20, 20)
    BORDER = (42, 42, 42)
    TEXT = (232, 232, 232)
    TEXT_DIM = (136, 136, 136)
    ACCENT = (68, 255, 136)

    img = Image.new('RGB', (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, 0), (W, 10)], fill=ACCENT)

    pad = 64
    box_l, box_r = pad - 20, W - pad + 20      # panel edges, as on the daily card
    box_w = box_r - box_l
    ins = 32                                   # panel inner padding

    def fit(text, kind, max_size, max_width, min_size=12):
        """Largest font of `kind` at which `text` fits max_width."""
        for size in range(max_size, min_size - 1, -2):
            f = _load_og_font(kind, size)
            if draw.textlength(text, font=f) <= max_width:
                return f
        return _load_og_font(kind, min_size)

    def fit_block(text, kind, max_size, max_width, max_height, min_size=12):
        """Like fit(), but bounded vertically too. The hero number is sized to
        fill its panel, and width alone let a 200px glyph run down over the
        line beneath it."""
        for size in range(max_size, min_size - 1, -2):
            f = _load_og_font(kind, size)
            bb = draw.textbbox((0, 0), text, font=f)
            if bb[2] - bb[0] <= max_width and bb[3] - bb[1] <= max_height:
                return f
        return _load_og_font(kind, min_size)

    def center(text, font, y, fill):
        draw.text(((W - draw.textlength(text, font=font)) / 2, y),
                  text, fill=fill, font=font)

    f_brand = _load_og_font('sans_bold', 28)
    f_date = _load_og_font('sans', 28)
    top = STORY_SAFE_TOP if story else 0
    draw.text((pad, top + 52), 'FREE SURF FORECAST', fill=TEXT_DIM, font=f_brand)
    draw.text((W - pad - draw.textlength(data['date'], font=f_date), top + 52),
              data['date'], fill=TEXT_DIM, font=f_date)
    draw.text((pad, top + 106), 'WEEKLY ACCURACY REPORT', fill=ACCENT, font=f_brand)

    f_head, head_size, head_lines = _fit_card_title(
        draw, '', W - 2 * pad, max_size=(72 if story else 68), min_size=44,
        lines=['The surf forecast', 'that grades itself'])
    y = top + 154
    for i, line in enumerate(head_lines):
        draw.text((pad, y + i * (head_size + 8)), line,
                  fill=(TEXT if i == 0 else ACCENT), font=f_head)
    y += len(head_lines) * (head_size + 8)

    # Block heights, then spread the leftover space as equal gaps so the
    # layout adapts to the taller story canvas (and to a missing spotlight)
    # instead of needing two hand-tuned coordinate sets.
    # The story used to enlarge every block, which was right when it had 1920px
    # to spend. After the safe margins it has 1500 of usable height against the
    # feed's 1350, so the two layouts now share their block sizes and the slack
    # distribution below spreads the small difference as wider gaps.
    hero_h = 300
    tile_h = 142
    lead_h = 212 if data.get('bins') else 0
    # 140, not 128: at 128 the name's descenders sat on the detail line's
    # ascenders on every real card (measured, 2-4px of overlap).
    spot_h = 140 if data.get('spotlight') else 0
    scope_h = 84 if story else 76
    foot_h = 100
    cta_h = 150 if story else 0

    blocks = [h for h in (hero_h, tile_h, lead_h, spot_h, scope_h) if h]
    # foot_top, not H - foot_h: on a story the footer band has to clear the
    # reply bar, so everything below the header is measured from there.
    foot_top = H - (STORY_SAFE_BOTTOM if story else 0) - foot_h
    content_bottom = foot_top - cta_h
    slack = content_bottom - y - sum(blocks)
    # No floor on the gap: a minimum that the slack cannot pay for pushes the
    # last block down through the call-to-action band, which is exactly how the
    # lead-time row ended up under the URL.
    gap = max(0, int(slack / (len(blocks) + 1)))
    y += gap

    # Hero: the average miss, in feet.
    draw.rectangle([(box_l, y), (box_r, y + hero_h)], fill=SURFACE, outline=BORDER)
    label = 'AVERAGE MISS VS NOAA BUOY OBSERVATIONS'
    draw.text((box_l + ins, y + 24), label, fill=TEXT_DIM,
              font=fit(label, 'sans', 26, box_w - 2 * ins))
    # Size the number to the free band between the label and the note, and
    # place it by its ink box rather than its text origin so it sits in that
    # band whatever size it lands on.
    note_y = y + hero_h - 50
    band_top = y + 76
    num = f"{data['mae_ft']:.1f}"
    f_num = fit_block(num, 'mono_bold', 220, box_w - 2 * ins - 200,
                      note_y - 16 - band_top)
    nb = draw.textbbox((0, 0), num, font=f_num)
    draw.text((box_l + ins - nb[0], band_top - nb[1]), num, fill=ACCENT, font=f_num)
    f_unit = _load_og_font('sans_bold', 60)
    ub = draw.textbbox((0, 0), 'ft', font=f_unit)
    draw.text((box_l + ins + (nb[2] - nb[0]) + 18 - ub[0],
               band_top + (nb[3] - nb[1]) - (ub[3] - ub[1]) - ub[1]),
              'ft', fill=TEXT_DIM, font=f_unit)
    note = 'How far our forecast wave height lands from the measured wave height.'
    draw.text((box_l + ins, note_y), note, fill=TEXT_DIM,
              font=fit(note, 'sans', 26, box_w - 2 * ins))
    y += hero_h + gap

    # Supporting stats.
    tiles = [(f"{data['n_pairs']:,}", 'forecasts scored'),
             (f"{data['n_stations']}", 'NOAA buoys'),
             (f"{data['window_days']} days", 'rolling window')]
    tw = (box_w - 2 * 16) // 3
    for i, (value, caption) in enumerate(tiles):
        tx = box_l + i * (tw + 16)
        draw.rectangle([(tx, y), (tx + tw, y + tile_h)], fill=SURFACE, outline=BORDER)
        draw.text((tx + 24, y + 26), value, fill=TEXT,
                  font=fit(value, 'mono_bold', 56, tw - 48))
        draw.text((tx + 24, y + tile_h - 46), caption, fill=TEXT_DIM,
                  font=fit(caption, 'sans', 26, tw - 48))
    y += tile_h + gap

    # Lead-time breakdown -- the part that makes the headline number credible,
    # so it gets a full-width panel rather than a footnote. An empty box says
    # nothing, so a stats file with no usable bins drops the panel entirely.
    lead_bins = data.get('bins') or []
    if lead_bins:
        draw.rectangle([(box_l, y), (box_r, y + lead_h)], fill=SURFACE, outline=BORDER)
        lead_title = 'AVERAGE MISS BY FORECAST LEAD TIME'
        draw.text((box_l + ins, y + 22), lead_title, fill=ACCENT,
                  font=fit(lead_title, 'sans_bold', 28, box_w - 2 * ins))
        cw = (box_w - 2 * ins) / len(lead_bins)
        for i, b in enumerate(lead_bins):
            cx = box_l + ins + i * cw
            if i:
                draw.line([(cx - 8, y + 78), (cx - 8, y + lead_h - 28)], fill=BORDER)
            value = f"{b['mae_ft']:.1f} ft"
            draw.text((cx, y + 80), value, fill=TEXT,
                      font=fit(value, 'mono_bold', 54, cw - 28))
            draw.text((cx, y + lead_h - 62), b['label'],
                      fill=ACCENT, font=fit(b['label'], 'sans_bold', 34, cw - 28))
            n_line = f"{b['n']:,} scored"
            draw.text((cx, y + lead_h - 32), n_line,
                      fill=TEXT_DIM, font=fit(n_line, 'sans', 24, cw - 28))
        y += lead_h + gap

    # Spotlight buoy (rotates weekly).
    spot = data.get('spotlight')
    if spot:
        draw.rectangle([(box_l, y), (box_r, y + spot_h)], fill=SURFACE, outline=BORDER)
        draw.text((box_l + ins, y + 20), 'BUOY OF THE WEEK', fill=ACCENT,
                  font=_load_og_font('sans_bold', 24))
        name = spot['name'] + (f" - {spot['region']}" if spot.get('region') else '')
        draw.text((box_l + ins, y + 54), name, fill=TEXT,
                  font=fit(name, 'sans_bold', 34, box_w - 2 * ins))
        detail = (f"{spot['mae_ft']:.1f} ft average miss over "
                  f"{spot['n']:,} scored forecasts")
        draw.text((box_l + ins, y + spot_h - 44), detail,
                  fill=TEXT_DIM, font=fit(detail, 'sans', 28, box_w - 2 * ins))
        y += spot_h + gap

    # Scope. Tides and buoys are US-only; the forecasts are not. Saying so on
    # the card keeps the claim honest without the caption having to carry it.
    scope_size = 30 if story else 26
    for i, line in enumerate(['Scored against NOAA buoys in United States waters.',
                              'Wave, wind and swell forecasts on the site are global.']):
        center(line, fit(line, 'sans', scope_size, W - 2 * pad),
               y + i * (scope_size + 12), TEXT_DIM)
    y += scope_h + gap

    if story:
        # A story carries no caption, so the image has to make the ask itself.
        # The API cannot attach a link sticker, so the profile link is the
        # only route off the image -- say so explicitly.
        cta_y = foot_top - cta_h + 30
        cta = 'freesurfforecast.com/accuracy'
        center(cta, fit(cta, 'sans_bold', 46, W - 2 * pad), cta_y, ACCENT)
        sub = 'Link in bio - every station, every number, downloadable.'
        center(sub, fit(sub, 'sans', 30, W - 2 * pad), cta_y + 68, TEXT_DIM)

    # The band still bleeds to the bottom edge so there is no seam under
    # Instagram's overlay, but its text stays above the reserved strip.
    draw.rectangle([(0, foot_top), (W, H)], fill=SURFACE)
    draw.line([(0, foot_top), (W, foot_top)], fill=BORDER)
    if not story:
        # The story already carries the URL in its call-to-action band, so
        # repeating it here would just be the same line twice.
        foot = 'freesurfforecast.com/accuracy'
        center(foot, fit(foot, 'sans_bold', 34, W - 2 * pad), foot_top + 18, TEXT)
    sub = f"Rolling {data['window_days']}-day window, rescored every 6 hours"
    center(sub, fit(sub, 'sans', 26, W - 2 * pad),
           foot_top + (34 if story else 60), TEXT_DIM)

    buf = io.BytesIO()
    if fmt == 'JPEG':
        img.save(buf, format='JPEG', quality=90, optimize=True, progressive=True)
    else:
        img.save(buf, format='PNG')
    return buf.getvalue()


def _serve_accuracy_card(fmt, story=False):
    """Shared body for the four accuracy card image routes."""
    from flask import abort
    data = cached('social:accuracy', _accuracy_card_data, ttl=3600)
    if not data:
        # A tripped publication guard is "not today", not a crash. Built by
        # hand rather than via abort() so the noindex header rides along on
        # the refusal too.
        resp = Response(f'accuracy card not published: '
                        f'{_ACCURACY_CARD_LAST_SKIP or "guard tripped"}\n',
                        status=503, mimetype='text/plain')
        resp.headers['X-Robots-Tag'] = 'noindex, nofollow'
        return resp
    try:
        img_bytes = _render_accuracy_card(data, fmt=fmt, story=story)
    except Exception as e:
        logger.error(f"Accuracy card render failed: {e}")
        abort(500)
    resp = Response(img_bytes, mimetype='image/jpeg' if fmt == 'JPEG' else 'image/png')
    resp.headers['Cache-Control'] = 'public, max-age=1800'
    resp.headers['X-Robots-Tag'] = 'noindex, nofollow'
    return resp


@app.route('/social/accuracy.jpg')
def social_accuracy_jpg():
    """Weekly accuracy card (1080x1350 JPEG). Instagram's publishing API
    rejects PNG, so this is the variant the posting pipeline uploads."""
    return _serve_accuracy_card('JPEG')


@app.route('/social/accuracy.png')
def social_accuracy_png():
    """Same card as PNG, for previewing the layout."""
    return _serve_accuracy_card('PNG')


@app.route('/social/accuracy-story.jpg')
def social_accuracy_story_jpg():
    """1080x1920 (9:16) story variant of the weekly accuracy card."""
    return _serve_accuracy_card('JPEG', story=True)


@app.route('/social/accuracy-story.png')
def social_accuracy_story_png():
    """PNG story variant, for previewing the layout."""
    return _serve_accuracy_card('PNG', story=True)


# Declared as a static rule so it wins over /api/social-card/<region_slug>;
# Werkzeug ranks rules without converters first, so "accuracy" never reaches
# the region lookup regardless of declaration order.
@app.route('/api/social-card/accuracy')
def social_accuracy_meta():
    """Caption + numbers matching /social/accuracy.jpg."""
    data = cached('social:accuracy', _accuracy_card_data, ttl=3600)
    if not data:
        resp = jsonify({'error': 'accuracy card not published',
                        'reason': _ACCURACY_CARD_LAST_SKIP or 'guard tripped'})
        resp.headers['X-Robots-Tag'] = 'noindex, nofollow'
        return resp, 503
    resp = jsonify({
        'kind': data['kind'],
        'date': data['date'],
        'caption': data['caption'],
        'image_url': data['image_url'],
        'image_url_png': data['image_url_png'],
        'story_image_url': data['story_image_url'],
        'stats': {
            'generated': data['generated'],
            'window_days': data['window_days'],
            'n_pairs': data['n_pairs'],
            'mae_ft': data['mae_ft'],
            'bias_ft': data['bias_ft'],
            'rmse_ft': data['rmse_ft'],
            'n_stations': data['n_stations'],
            'bins': data['bins'],
            'spotlight': data['spotlight'],
        },
    })
    resp.headers['Cache-Control'] = 'public, max-age=1800'
    resp.headers['X-Robots-Tag'] = 'noindex, nofollow'
    return resp



# --- Daily highlight card ---------------------------------------------------
# A rotating "what is remarkable on the ocean right now" card, built entirely
# from observations rather than forecasts: every number on it was measured by an
# instrument in the water. The whole thing costs one HTTP request, because NDBC
# publishes the latest observation from every station on its network as a single
# file rather than one endpoint per buoy.

NDBC_LATEST_OBS_URL = 'https://www.ndbc.noaa.gov/data/latest_obs/latest_obs.txt'
NDBC_LATEST_OBS_TTL = 1800

# Observations older than this are not "right now", and a thin read of the
# network is not a superlative -- on a bad fetch a handful of stations would
# crown whichever one happened to report.
HIGHLIGHT_OBS_MAX_AGE_H = 6
HIGHLIGHT_MIN_STATIONS = 40

# How close a buoy must sit to a spot we actually forecast to count as "on a
# coast we serve". 250 km covers the offshore wave buoys that drive a coastline
# without reaching across an ocean basin.
HIGHLIGHT_SERVED_KM = 250.0

# The editorial bar. A superlative is only worth an audience's attention when it

# is actually exceptional: "biggest seas today, 6 ft" is a fact, but posting it
# teaches people to scroll past. Below these floors the card is skipped rather
# than posted, and the publisher treats that as a normal quiet day. In August
# the network tops out around 9 ft and 15 s, so quiet days are expected; in a
# North Pacific winter these clear easily.
# Tuned against a real mid-August read of the network (global max 8.5 ft, 15 s,
# 23 kt -- a genuinely flat day everywhere). At a 12 ft / 16 s / 40 kt bar the
# card would have gone silent for most of the summer. Period gets the most
# forgiving bar on purpose: 14 s of groundswell somewhere is the reading a surf
# audience actually cares about, and it is the one that still fires in July.
HIGHLIGHT_FLOORS = {
    'biggest-seas': 10.0,      # feet
    'longest-period': 14.0,    # seconds
    'strongest-wind': 35.0,    # knots
}

# Rotation order. The card walks this list starting at today's index and posts
# the first kind that clears its floor, so a flat day for seas can still yield a
# long-period card instead of nothing.
HIGHLIGHT_ROTATION = ['biggest-seas', 'longest-period', 'strongest-wind']

# A dominant period is meaningless on a flat sea: a 20 s reading under 6 inches
# of swell is the sensor picking up background noise, not a groundswell.
HIGHLIGHT_PERIOD_MIN_WVHT_M = 0.5

_HIGHLIGHT_CARD_LAST_SKIP = None

M_TO_FT = 3.28084
MS_TO_KT = 1.94384


def _ndbc_station_names():
    """id -> station record, for naming a winner. Restricting the search to
    stations we hold names for is deliberate: the aggregate file carries 843
    stations including unnamed platforms and moorings, and a card reading
    'biggest seas: buoy 63115' is not worth posting."""
    global _NDBC_BY_ID
    try:
        return _NDBC_BY_ID
    except NameError:
        pass
    _NDBC_BY_ID = {str(s.get('id')): s for s in NDBC_STATIONS if s.get('id')}
    return _NDBC_BY_ID


def _parse_latest_obs(text):
    """Parse NDBC's aggregate latest_obs file.

    Columns are fixed and every missing value is the literal 'MM', so field
    positions hold on every row -- but only if the row is complete, hence the
    length check. Getting these offsets wrong is silent and produces plausible
    nonsense (a 350-second dominant period), so the header is asserted rather
    than assumed.
    """
    names = _ndbc_station_names()
    rows = []
    newest = None
    for line in text.splitlines():
        if not line or line.startswith('#'):
            continue
        f = line.split()
        if len(f) < 19:
            continue
        sid = f[0]
        st = names.get(sid)
        if not st:
            continue

        def num(i):
            try:
                v = float(f[i])
            except (ValueError, IndexError):
                return None
            return v

        try:
            when = datetime(int(f[3]), int(f[4]), int(f[5]),
                            int(f[6]), int(f[7]), tzinfo=timezone.utc)
        except (ValueError, IndexError):
            continue
        if newest is None or when > newest:
            newest = when
        rows.append({
            'id': sid,
            'name': st.get('name') or sid,
            'lat': num(1), 'lon': num(2),
            'time': when,
            'wspd_ms': num(9), 'gust_ms': num(10),
            'wvht_m': num(11), 'dpd_s': num(12), 'apd_s': num(13),
            'mwd_deg': num(14), 'wtmp_c': num(18),
        })
    return rows, newest


def _fetch_ndbc_latest_obs():
    try:
        resp = requests.get(NDBC_LATEST_OBS_URL, timeout=25)
        if not resp.ok:
            logger.warning(f"NDBC latest_obs HTTP {resp.status_code}")
            return None
        header = resp.text.split('\n', 1)[0]
        # The parser is entirely positional. If NDBC ever reorders the file,
        # fail loudly here rather than publish confident nonsense.
        expected = ['#STN', 'LAT', 'LON', 'YYYY', 'MM', 'DD', 'hh', 'mm',
                    'WDIR', 'WSPD', 'GST', 'WVHT', 'DPD', 'APD', 'MWD']
        if header.split()[:15] != expected:
            logger.warning(f"NDBC latest_obs header changed: {header[:120]}")
            return None
        rows, newest = _parse_latest_obs(resp.text)
        if not rows:
            return None
        return {'rows': rows, 'newest': newest}
    except Exception as e:
        logger.warning(f"NDBC latest_obs fetch failed: {e}")
        return None


def _get_ndbc_latest_obs():
    return cached('ndbc:latest_obs', _fetch_ndbc_latest_obs,
                  ttl=NDBC_LATEST_OBS_TTL)


def _served_buoy_ids(rows):
    """Ids of buoys within HIGHLIGHT_SERVED_KM of a spot we forecast.

    The spot list is static, so this is memoised on the station geometry
    rather than recomputed per card.
    """
    global _SERVED_BUOY_CACHE
    key = len(rows)
    if _SERVED_BUOY_CACHE and _SERVED_BUOY_CACHE[0] == key:
        return _SERVED_BUOY_CACHE[1]
    spots = [(loc['lat'], loc['lon']) for loc in LOCATION_BY_SLUG.values()
             if loc.get('lat') is not None and loc.get('lon') is not None]
    served = set()
    for r in rows:
        if r.get('lat') is None or r.get('lon') is None:
            continue
        for slat, slon in spots:
            # Cheap degree-box reject before the trigonometry; 250 km is under
            # 2.3 deg of latitude anywhere.
            if abs(r['lat'] - slat) > 3.0:
                continue
            if haversine_distance(r['lat'], r['lon'], slat, slon) <= HIGHLIGHT_SERVED_KM:
                served.add(r['id'])
                break
    _SERVED_BUOY_CACHE = (key, served)
    return served


_SERVED_BUOY_CACHE = None


def _highlight_candidates(obs, kind):
    """Winner for one kind, or None when nothing clears the floor.

    Every reading is stamped with its own observation time, so a station that
    stopped reporting two days ago cannot win on a stale value.
    """
    now = datetime.now(timezone.utc)
    floor = HIGHLIGHT_FLOORS[kind]
    fresh = [r for r in obs['rows']
             if (now - r['time']).total_seconds() <= HIGHLIGHT_OBS_MAX_AGE_H * 3600]
    if len(fresh) < HIGHLIGHT_MIN_STATIONS:
        return None, f'only {len(fresh)} stations reporting within {HIGHLIGHT_OBS_MAX_AGE_H}h'

    # Prefer a winner on a coast we actually forecast, and only fall back to the
    # whole network when our own coasts have nothing exceptional.
    #
    # The global maximum is almost always somewhere nobody reading this can
    # surf -- American Samoa, the Aleutians, a mid-Pacific buoy -- which makes
    # the card un-taggable and irrelevant to an audience that reads
    # Wrightsville, Avalon and Virginia Beach. But the floors below were tuned
    # against the GLOBAL pool, so filtering outright would have gone silent for
    # most of the summer. Preference with fallback keeps the feed alive and
    # makes it local whenever local is worth posting.
    served_ids = _served_buoy_ids(obs['rows'])
    served = [r for r in fresh if r['id'] in served_ids]
    last_why = 'no stations in either pool'
    for scope, pool_rows in (('served', served), ('global', fresh)):
        if not pool_rows:
            continue
        pick, why = _highlight_pick_from(pool_rows, kind, floor)
        if pick:
            pick['scope'] = scope
            return pick, None
        last_why = why
    return None, last_why


def _highlight_pick_from(fresh, kind, floor):
    """Best reading of one kind within a given pool, or (None, reason)."""

    if kind == 'biggest-seas':
        pool = [r for r in fresh if r['wvht_m']]
        if not pool:
            return None, 'no wave heights reported'
        win = max(pool, key=lambda r: r['wvht_m'])
        value = win['wvht_m'] * M_TO_FT
        if value < floor:
            return None, f'biggest seas {value:.1f} ft, below the {floor:.0f} ft bar'
        return {'kind': kind, 'station': win, 'value': value, 'unit': 'ft'}, None

    if kind == 'longest-period':
        pool = [r for r in fresh if r['dpd_s'] and r['wvht_m']
                and r['wvht_m'] >= HIGHLIGHT_PERIOD_MIN_WVHT_M]
        if not pool:
            return None, 'no usable dominant periods reported'
        # Ties are common -- the network reports whole seconds -- so break them
        # on wave height: a 16 s reading under 10 ft is the better story.
        win = max(pool, key=lambda r: (r['dpd_s'], r['wvht_m']))
        value = win['dpd_s']
        if value < floor:
            return None, f'longest period {value:.0f} s, below the {floor:.0f} s bar'
        return {'kind': kind, 'station': win, 'value': value, 'unit': 's'}, None

    if kind == 'strongest-wind':
        pool = [r for r in fresh if r['wspd_ms']]
        if not pool:
            return None, 'no wind speeds reported'
        win = max(pool, key=lambda r: r['wspd_ms'])
        value = win['wspd_ms'] * MS_TO_KT
        if value < floor:
            return None, f'strongest wind {value:.0f} kt, below the {floor:.0f} kt bar'
        return {'kind': kind, 'station': win, 'value': value, 'unit': 'kt'}, None

    return None, f'unknown kind {kind}'


def _highlight_headline(pick):
    """Headline, sub-line and the supporting stat tiles for a winner."""
    st, kind = pick['station'], pick['kind']
    wv_ft = st['wvht_m'] * M_TO_FT if st['wvht_m'] else None
    tiles = []
    # The sub-line has to match the pool the winner actually came from --
    # "on the buoy network" is a false claim when a bigger reading exists
    # somewhere we do not forecast.
    network = ('on coasts we forecast' if pick.get('scope') == 'served'
               else 'on the buoy network')
    if kind == 'biggest-seas':
        head = ['Biggest seas', network]
        value = f"{pick['value']:.1f}"
        unit = 'ft'
        label = 'SIGNIFICANT WAVE HEIGHT, MEASURED'
        note = ('Significant wave height is the average of the highest third. '
                'Individual waves run larger.')
        if st['dpd_s']:
            tiles.append((f"{st['dpd_s']:.0f} s", 'dominant period'))
    elif kind == 'longest-period':
        head = ['Longest swell', 'running right now']
        value = f"{pick['value']:.0f}"
        unit = 's'
        label = 'DOMINANT WAVE PERIOD, MEASURED'
        # Deep-water group velocity, g*T/(4*pi) ~ 0.78*T m/s. This is the speed
        # the swell energy travels at, which is a fact about the reading. How
        # far away it was generated is NOT -- that needs the swell's age, which
        # a single observation cannot give, so the card does not claim it.
        kt = 0.78 * pick['value'] * MS_TO_KT
        head_note = f'That energy is moving at about {kt:.0f} knots in open water.'
        note = ('Long period means the swell was generated far away and has '
                'outrun the local wind. ' + head_note)
        if wv_ft:
            tiles.append((f'{wv_ft:.1f} ft', 'wave height'))
    else:
        head = ['Strongest wind', network]
        value = f"{pick['value']:.0f}"
        unit = 'kt'
        label = 'SUSTAINED WIND SPEED, MEASURED'
        note = 'Sustained wind, not a gust. Gusts run higher.'
        if st['gust_ms']:
            tiles.append((f"{st['gust_ms'] * MS_TO_KT:.0f} kt", 'peak gust'))
        if wv_ft:
            tiles.append((f'{wv_ft:.1f} ft', 'seas'))

    if st['wtmp_c'] is not None and len(tiles) < 2:
        tiles.append((f"{st['wtmp_c'] * 9 / 5 + 32:.0f}F", 'water temp'))
    tiles.append((st['time'].strftime('%H:%MZ'), 'observed'))
    return head, value, unit, label, note, tiles[:3]


def _highlight_card_data(kind=None):
    """Data for the daily highlight card, or None when nothing is worth posting.

    Walks the rotation from today's slot and takes the first kind that clears
    its floor, so a flat day for one measure still yields a card from another
    rather than a silent gap in the feed.
    """
    global _HIGHLIGHT_CARD_LAST_SKIP
    obs = _get_ndbc_latest_obs()
    if not obs:
        _HIGHLIGHT_CARD_LAST_SKIP = 'buoy observations unavailable'
        logger.warning('Highlight card skipped: observations unavailable')
        return None

    age_h = (datetime.now(timezone.utc) - obs['newest']).total_seconds() / 3600
    if age_h > HIGHLIGHT_OBS_MAX_AGE_H:
        _HIGHLIGHT_CARD_LAST_SKIP = (
            f'newest observation is {age_h:.1f}h old '
            f'(max {HIGHLIGHT_OBS_MAX_AGE_H}h)')
        logger.warning(f'Highlight card skipped: {_HIGHLIGHT_CARD_LAST_SKIP}')
        return None

    if kind:
        order = [kind] if kind in HIGHLIGHT_FLOORS else []
        if not order:
            _HIGHLIGHT_CARD_LAST_SKIP = f'unknown kind {kind}'
            return None
    else:
        start = datetime.now(timezone.utc).timetuple().tm_yday % len(HIGHLIGHT_ROTATION)
        order = HIGHLIGHT_ROTATION[start:] + HIGHLIGHT_ROTATION[:start]

    pick, reasons = None, []
    for k in order:
        pick, why = _highlight_candidates(obs, k)
        if pick:
            break
        reasons.append(why)
    if not pick:
        _HIGHLIGHT_CARD_LAST_SKIP = '; '.join(r for r in reasons if r)
        logger.info(f'Highlight card skipped: {_HIGHLIGHT_CARD_LAST_SKIP}')
        return None

    st = pick['station']
    head, value, unit, label, note, tiles = _highlight_headline(pick)
    date_str = datetime.now(timezone.utc).strftime('%b %-d')

    where = st['name']
    lines = [f"{head[0]} {head[1]} - {date_str}", '']
    if pick['kind'] == 'biggest-seas':
        lines.append(f"{value} ft of significant wave height at {where}, "
                     f"measured by NOAA buoy {st['id']}.")
    elif pick['kind'] == 'longest-period':
        lines.append(f"A {value}-second dominant period at {where}, "
                     f"measured by NOAA buoy {st['id']}.")
    else:
        lines.append(f"{value} knots of sustained wind at {where}, "
                     f"measured by NOAA buoy {st['id']}.")
    lines.append('')
    lines.append(note)
    lines.append('')
    lines.append('Every number here was measured by an instrument in the water, '
                 'not modelled. We check our own forecasts against these same '
                 'buoys and publish the error.')
    lines.append('')
    lines.append('Free 16-day forecasts for any coastline, plus live buoys, '
                 'tides and cams: freesurfforecast.com')
    lines.append('')
    lines.append(f'{SOCIAL_BASE_HASHTAGS} #buoy #ndbc #swell #oceanography')

    # One extra request, for the winning station only. Absence is not a
    # failure: plenty of stations report height and period without publishing a
    # spectrum, and the card falls back to a full-width map.
    spectrum = None
    try:
        spectrum = _spectrum_for_card(st['id'])
        # The headline period and the spectrum's peak are two different
        # measurements and can be minutes apart. A card reading "17 s" next to a
        # plot labelled "12s" looks like an error rather than like nuance, so
        # drop the plot instead of arguing with the number above it.
        if (spectrum and pick['kind'] == 'longest-period'
                and abs(spectrum['peak'][0] - pick['value']) > 3.0):
            logger.info(f"Highlight spectrum dropped for {st['id']}: peak "
                        f"{spectrum['peak'][0]:.1f}s vs headline {pick['value']:.0f}s")
            spectrum = None
    except Exception as e:
        logger.warning(f"Highlight spectrum failed for {st['id']}: {e}")

    _HIGHLIGHT_CARD_LAST_SKIP = None
    return {
        'kind': 'highlight',
        'spectrum': spectrum,
        'highlight': pick['kind'],
        'date': date_str,
        'observed': st['time'].strftime('%Y-%m-%dT%H:%MZ'),
        'station': {'id': st['id'], 'name': st['name'],
                    'lat': st['lat'], 'lon': st['lon']},
        'value': value, 'unit': unit,
        'head': head, 'label': label, 'note': note, 'tiles': tiles,
        'n_stations': len(obs['rows']),
        'caption': '\n'.join(lines),
        'image_url': 'https://freesurfforecast.com/social/highlight.jpg',
        'image_url_png': 'https://freesurfforecast.com/social/highlight.png',
        'story_image_url': 'https://freesurfforecast.com/social/highlight-story.jpg',
    }


# Matches the thresholds and colours the on-page buoy chart uses, so the two
# figures classify a swell the same way and a reader moving between them is not
# told two different things.
SPECTRUM_SWELL_TYPES = (
    (12.0, 'Ground swell', (51, 136, 255)),
    (9.0, 'Mid-period swell', (217, 119, 6)),
    (0.0, 'Wind swell', (255, 102, 68)),
)

SPECTRUM_MIN_S = 4.0
SPECTRUM_MAX_S = 22.0
# Two peaks are only worth calling separate swells if they are properly apart.
# Adjacent bins either side of one crest are the same swell described twice.
SPECTRUM_PEAK_SEPARATION_S = 3.0


def _swell_type(period):
    for floor, name, colour in SPECTRUM_SWELL_TYPES:
        if period >= floor:
            return name, colour
    return SPECTRUM_SWELL_TYPES[-1][1], SPECTRUM_SWELL_TYPES[-1][2]


NDBC_SPECTRUM_RETRY_WAIT_S = 2


def _get_ndbc_spectrum(station_id, retries=2, wait_s=None):
    """The station's 1D spectrum, retried once.

    cached() does not store a None, so a failed fetch is not sticky -- but the
    built card is cached for half an hour, so a single slow response from NDBC
    during a cold start locks in a spectrum-less card for that whole window.
    The card is built once per half hour and posted once a day; one retry is
    cheap insurance against the post quietly losing its plot.
    """
    for attempt in range(retries):
        spec = cached(f'ndbc:spec:{station_id}',
                      lambda: _fetch_ndbc_spectrum(station_id), ttl=1800)
        if spec:
            return spec
        if attempt < retries - 1:
            time.sleep(NDBC_SPECTRUM_RETRY_WAIT_S if wait_s is None else wait_s)
    return None


def _spectrum_for_card(station_id):
    """The 1D energy spectrum, reduced to what the card plots.

    Returns points sorted by period with the primary peak and, when there is
    one, a well-separated secondary peak -- the wind sea sitting under a
    groundswell, which is the part a single dominant-period number hides.
    """
    spec = _get_ndbc_spectrum(station_id)
    if not spec:
        return None
    freqs, energy = spec.get('frequencies') or [], spec.get('energy') or []
    if len(freqs) != len(energy) or len(freqs) < 8:
        return None
    pts = []
    for f, e in zip(freqs, energy):
        if not f or f <= 0 or e is None or e < 0:
            continue
        period = 1.0 / f
        if SPECTRUM_MIN_S <= period <= SPECTRUM_MAX_S:
            pts.append((period, e))
    if len(pts) < 6:
        return None
    pts.sort()
    peak_e = max(e for _, e in pts)
    if peak_e <= 0:
        return None
    peak_p = next(p for p, e in pts if e == peak_e)
    rest = [(p, e) for p, e in pts
            if abs(p - peak_p) >= SPECTRUM_PEAK_SEPARATION_S]
    second = None
    if rest:
        s_e = max(e for _, e in rest)
        # A bump at a tenth of the main peak is not a second swell, it is the
        # tail of the first one.
        if s_e >= peak_e * 0.25:
            second = (next(p for p, e in rest if e == s_e), s_e)
    return {'points': pts, 'peak': (peak_p, peak_e), 'second': second}


def _draw_spectrum(img, x, y, w, h, spec,
                   bg=(20, 20, 20), grid=(42, 42, 42), text=(136, 136, 136),
                   accent=(68, 255, 136)):
    """Plot wave energy against period.

    Drawn into its own image and pasted, for the same reason the map is: PIL
    does not clip to a region, so a curve leaving the panel would be painted
    across the rest of the card.

    Period on the x axis rather than frequency: the card's headline number is a
    period, and the point of the plot is that a reader can see where that number
    comes from -- and see the second swell the number hides.
    """
    from PIL import Image, ImageDraw
    tile = Image.new('RGB', (int(w), int(h)), bg)
    d = ImageDraw.Draw(tile)

    # pad_t leaves room for the panel title AND the peak labels beneath it.
    # At 44 the labels were drawn straight through "WAVE ENERGY BY PERIOD".
    pad_l, pad_r, pad_t, pad_b = 16, 16, 76, 34
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    if pw <= 10 or ph <= 10:
        img.paste(tile, (int(x), int(y)))
        return False

    f_lab = _load_og_font('sans_bold', 22)
    f_tick = _load_og_font('sans', 20)
    d.text((pad_l, 10), 'WAVE ENERGY BY PERIOD', fill=text, font=f_lab)

    peak_e = spec['peak'][1]

    def px(period):
        # Reversed, long period on the LEFT, matching the on-page buoy chart,
        # which sorts its points descending for the same reason: the swell a
        # reader cares about should be the one they read first.
        return pad_l + (SPECTRUM_MAX_S - period) / (SPECTRUM_MAX_S - SPECTRUM_MIN_S) * pw

    def py(e):
        return pad_t + ph - (e / peak_e) * ph

    for tick in (5, 10, 15, 20):
        tx = px(tick)
        d.line([(tx, pad_t), (tx, pad_t + ph)], fill=grid, width=1)
        label = f'{tick}s'
        d.text((tx - d.textlength(label, font=f_tick) / 2, pad_t + ph + 8),
               label, fill=text, font=f_tick)
    d.line([(pad_l, pad_t + ph), (pad_l + pw, pad_t + ph)], fill=grid, width=2)

    pts = [(px(p), py(e)) for p, e in spec['points']]
    # Filled area, so the two swells read as mass rather than as a squiggle.
    poly = [(pts[0][0], pad_t + ph)] + pts + [(pts[-1][0], pad_t + ph)]
    d.polygon(poly, fill=(24, 52, 40))
    d.line(pts, fill=accent, width=4, joint='curve')

    for period in (spec['peak'][0],
                   spec['second'][0] if spec['second'] else None):
        if period is None:
            continue
        colour = _swell_type(period)[1]
        mx = px(period)
        d.line([(mx, pad_t + 6), (mx, pad_t + ph)], fill=colour, width=2)
        lab = f'{period:.0f}s'
        lw = d.textlength(lab, font=f_lab)
        # Keep the label inside the panel when the peak sits against an edge.
        lx = min(max(mx - lw / 2, pad_l), pad_l + pw - lw)
        d.text((lx, pad_t - 30), lab, fill=colour, font=f_lab)

    img.paste(tile, (int(x), int(y)))
    return True


def _draw_mini_map(img, x, y, w, h, lat, lon, span_deg=16,
                   ocean=(14, 22, 30), land=(38, 42, 46),
                   edge=(60, 66, 72), marker=(68, 255, 136)):
    """Draw a small equirectangular map centred on a buoy.

    Rendered into its own image and pasted, NOT drawn onto the card directly:
    PIL does not clip a polygon to a region, so a landmass extending past the
    panel is painted straight across the rest of the card. The first version did
    exactly that and covered the headline and the hero number with Alaska.

    The land polygons are already in memory for the beach-orientation code, so
    this costs no network and no tiles. Longitude is scaled by cos(lat) so a Gulf
    of Alaska buoy is not stretched into a smear.
    """
    from PIL import Image, ImageDraw
    tile = Image.new('RGB', (int(w), int(h)), ocean)
    if COASTLINE_DATA is None:
        img.paste(tile, (int(x), int(y)))
        return False
    d = ImageDraw.Draw(tile)

    lat_span = span_deg
    lon_span = span_deg * (w / h) / max(0.25, math.cos(math.radians(lat)))
    lat0, lat1 = lat - lat_span / 2, lat + lat_span / 2
    lon0, lon1 = lon - lon_span / 2, lon + lon_span / 2

    def project(plat, plon):
        return ((plon - lon0) / (lon1 - lon0) * w,
                (lat1 - plat) / (lat1 - lat0) * h)   # north is up

    bboxes = COASTLINE_DATA['land_bboxes']
    offsets = COASTLINE_DATA['land_parts_offsets']
    verts = COASTLINE_DATA['land_vertices']
    # bbox columns are (minlat, maxlat, minlon, maxlon)
    mask = ((bboxes[:, 0] <= lat1) & (bboxes[:, 1] >= lat0) &
            (bboxes[:, 2] <= lon1) & (bboxes[:, 3] >= lon0))
    drawn = 0
    for idx in np.where(mask)[0]:
        ring = verts[offsets[idx]:offsets[idx + 1]]
        if len(ring) < 3:
            continue
        pts = [project(float(pt[0]), float(pt[1])) for pt in ring]
        try:
            d.polygon(pts, fill=land, outline=edge)
            drawn += 1
        except Exception:
            continue

    # The buoy: a filled dot inside two rings, so it reads against land or sea.
    mx, my = project(lat, lon)
    for r, width in ((26, 3), (16, 3)):
        d.ellipse([(mx - r, my - r), (mx + r, my + r)], outline=marker, width=width)
    d.ellipse([(mx - 7, my - 7), (mx + 7, my + 7)], fill=marker)
    img.paste(tile, (int(x), int(y)))
    return drawn > 0


def _render_highlight_card(data, fmt='PNG', story=False):
    """Render the daily highlight card: 1080x1350 (feed) or 1080x1920 (story).

    Shares the accuracy card's structure and safe-margin handling; see
    STORY_SAFE_TOP for why the story insets its content.
    """
    from PIL import Image, ImageDraw
    import io

    W, H = 1080, (1920 if story else 1350)
    BG = (10, 10, 10)
    SURFACE = (20, 20, 20)
    BORDER = (42, 42, 42)
    TEXT = (232, 232, 232)
    TEXT_DIM = (136, 136, 136)
    ACCENT = (68, 255, 136)

    img = Image.new('RGB', (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, 0), (W, 10)], fill=ACCENT)

    pad = 64
    box_l, box_r = pad - 20, W - pad + 20
    box_w = box_r - box_l
    ins = 32

    def fit(text, kind, max_size, max_width, min_size=12):
        for size in range(max_size, min_size - 1, -2):
            f = _load_og_font(kind, size)
            if draw.textlength(text, font=f) <= max_width:
                return f
        return _load_og_font(kind, min_size)

    def center(text, font, y, fill):
        draw.text(((W - draw.textlength(text, font=font)) / 2, y),
                  text, fill=fill, font=font)

    def wrap(text, font, max_width):
        words, lines, cur = text.split(), [], ''
        for word in words:
            trial = f'{cur} {word}'.strip()
            if draw.textlength(trial, font=font) <= max_width or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
        return lines

    top = STORY_SAFE_TOP if story else 0
    f_brand = _load_og_font('sans_bold', 28)
    f_date = _load_og_font('sans', 28)
    draw.text((pad, top + 52), 'FREE SURF FORECAST', fill=TEXT_DIM, font=f_brand)
    draw.text((W - pad - draw.textlength(data['date'], font=f_date), top + 52),
              data['date'], fill=TEXT_DIM, font=f_date)
    draw.text((pad, top + 106), 'MEASURED TODAY', fill=ACCENT, font=f_brand)

    f_head, head_size, head_lines = _fit_card_title(
        draw, '', W - 2 * pad, max_size=68, min_size=40, lines=data['head'])
    y = top + 154
    for i, line in enumerate(head_lines):
        draw.text((pad, y + i * (head_size + 8)), line,
                  fill=(TEXT if i == 0 else ACCENT), font=f_head)
    y += len(head_lines) * (head_size + 8)

    hero_h = 290
    map_h = 380
    tile_h = 142 if data.get('tiles') else 0
    foot_h = 100
    cta_h = 150 if story else 0
    foot_top = H - (STORY_SAFE_BOTTOM if story else 0) - foot_h
    content_bottom = foot_top - cta_h
    blocks = [h for h in (hero_h, map_h, tile_h) if h]
    slack = content_bottom - y - sum(blocks)
    gap = max(0, int(slack / (len(blocks) + 1)))
    y += gap

    # Hero: the measurement.
    draw.rectangle([(box_l, y), (box_r, y + hero_h)], fill=SURFACE, outline=BORDER)
    draw.text((box_l + ins, y + 22), data['label'], fill=TEXT_DIM,
              font=fit(data['label'], 'sans', 26, box_w - 2 * ins))
    f_val = _load_og_font('mono_bold', 150)
    vb = draw.textbbox((0, 0), data['value'], font=f_val)
    draw.text((box_l + ins - vb[0], y + 74 - vb[1]), data['value'],
              fill=ACCENT, font=f_val)
    f_unit = _load_og_font('sans_bold', 56)
    ub = draw.textbbox((0, 0), data['unit'], font=f_unit)
    draw.text((box_l + ins + (vb[2] - vb[0]) + 16 - ub[0],
               y + 74 + (vb[3] - vb[1]) - (ub[3] - ub[1]) - ub[1]),
              data['unit'], fill=TEXT_DIM, font=f_unit)
    f_note = _load_og_font('sans', 25)
    note_lines = wrap(data['note'], f_note, box_w - 2 * ins)[:2]
    for i, line in enumerate(note_lines):
        draw.text((box_l + ins, y + hero_h - 66 + i * 30), line,
                  fill=TEXT_DIM, font=f_note)
    y += hero_h + gap

    # Where it was measured, and -- when the station publishes one -- the
    # spectrum it was measured from. The two share the band, so adding the
    # spectrum costs no height.
    st = data['station']
    spec = data.get('spectrum')
    cap_h = 86
    plot_h = map_h - cap_h
    map_w = (box_w - 16) // 2 if spec else box_w

    _draw_mini_map(img, box_l, y, map_w, plot_h,
                   st['lat'], st['lon'], ocean=(12, 20, 28),
                   land=(36, 40, 44), edge=(58, 64, 70), marker=ACCENT)
    draw.rectangle([(box_l, y), (box_l + map_w, y + plot_h)], outline=BORDER)
    draw.rectangle([(box_l, y + plot_h), (box_l + map_w, y + map_h)],
                   fill=SURFACE, outline=BORDER)
    name = st['name']
    draw.text((box_l + ins, y + plot_h + 14), name, fill=TEXT,
              font=fit(name, 'sans_bold', 34, map_w - 2 * ins))
    sub = f"NOAA buoy {st['id']}  -  {abs(st['lat']):.1f}{'N' if st['lat'] >= 0 else 'S'}, " \
          f"{abs(st['lon']):.1f}{'E' if st['lon'] >= 0 else 'W'}"
    draw.text((box_l + ins, y + plot_h + 52), sub, fill=TEXT_DIM,
              font=fit(sub, 'sans', 25, map_w - 2 * ins))

    if spec:
        sx = box_l + map_w + 16
        sw = box_r - sx
        _draw_spectrum(img, sx, y, sw, plot_h, spec, bg=SURFACE, grid=BORDER,
                       text=TEXT_DIM, accent=ACCENT)
        draw.rectangle([(sx, y), (sx + sw, y + plot_h)], outline=BORDER)
        draw.rectangle([(sx, y + plot_h), (box_r, y + map_h)],
                       fill=SURFACE, outline=BORDER)
        # Derived, not asserted: two peaks at 16s and 13s are both groundswell,
        # and calling that "groundswell over local wind sea" would be wrong.
        primary_type = _swell_type(spec['peak'][0])[0]
        if spec.get('second'):
            head_txt = f"Two swells: {spec['peak'][0]:.0f}s and {spec['second'][0]:.0f}s"
            second_type = _swell_type(spec['second'][0])[0]
            sub_txt = (f'{primary_type} over {second_type.lower()}'
                       if second_type != primary_type
                       else f'Two {primary_type.lower()} peaks')
        else:
            head_txt = f"One swell, peaking at {spec['peak'][0]:.0f}s"
            sub_txt = f'{primary_type}, energy at a single period'
        draw.text((sx + ins, y + plot_h + 14), head_txt, fill=TEXT,
                  font=fit(head_txt, 'sans_bold', 30, sw - 2 * ins))
        draw.text((sx + ins, y + plot_h + 52), sub_txt, fill=TEXT_DIM,
                  font=fit(sub_txt, 'sans', 25, sw - 2 * ins))
    y += map_h + gap

    # Supporting readings.
    if tile_h:
        tiles = data['tiles']
        cw = (box_w - (len(tiles) - 1) * 16) // len(tiles)
        for i, (value, label) in enumerate(tiles):
            cx = box_l + i * (cw + 16)
            draw.rectangle([(cx, y), (cx + cw, y + tile_h)],
                           fill=SURFACE, outline=BORDER)
            draw.text((cx + 24, y + 26), str(value), fill=TEXT,
                      font=fit(str(value), 'mono_bold', 52, cw - 44))
            draw.text((cx + 24, y + tile_h - 44), label, fill=TEXT_DIM,
                      font=fit(label, 'sans', 25, cw - 44))
        y += tile_h + gap

    if story:
        # A story carries no caption, so the image has to make the ask itself.
        cta_y = foot_top - cta_h + 30
        cta = 'freesurfforecast.com'
        center(cta, fit(cta, 'sans_bold', 46, W - 2 * pad), cta_y, ACCENT)
        sub = 'Link in bio - forecasts, buoys, tides and cams. Free.'
        center(sub, fit(sub, 'sans', 30, W - 2 * pad), cta_y + 68, TEXT_DIM)

    draw.rectangle([(0, foot_top), (W, H)], fill=SURFACE)
    draw.line([(0, foot_top), (W, foot_top)], fill=BORDER)
    if not story:
        foot = 'freesurfforecast.com'
        center(foot, fit(foot, 'sans_bold', 34, W - 2 * pad), foot_top + 18, TEXT)
    obs = f"Observed {data['observed'][-6:]} - {data['n_stations']} buoys read"
    center(obs, fit(obs, 'sans', 26, W - 2 * pad),
           foot_top + (34 if story else 60), TEXT_DIM)

    buf = io.BytesIO()
    if fmt == 'JPEG':
        img.save(buf, format='JPEG', quality=90, optimize=True, progressive=True)
    else:
        img.save(buf, format='PNG')
    return buf.getvalue()


def _serve_highlight_card(fmt, story=False):
    from flask import abort, request as _rq
    kind = _rq.args.get('kind') or None
    key = f'social:highlight:{kind or "auto"}'
    data = cached(key, lambda: _highlight_card_data(kind), ttl=1800)
    if not data:
        resp = Response('', status=503)
        resp.headers['X-Robots-Tag'] = 'noindex, nofollow'
        return resp
    try:
        img_bytes = _render_highlight_card(data, fmt=fmt, story=story)
    except Exception as e:
        logger.error(f"Highlight card render failed: {e}")
        abort(500)
    resp = Response(img_bytes,
                    mimetype='image/jpeg' if fmt == 'JPEG' else 'image/png')
    resp.headers['Cache-Control'] = 'public, max-age=1800'
    resp.headers['X-Robots-Tag'] = 'noindex, nofollow'
    return resp


@app.route('/social/highlight.jpg')
def social_highlight_jpg():
    """Daily highlight card (1080x1350 JPEG) -- what Instagram is handed."""
    return _serve_highlight_card('JPEG')


@app.route('/social/highlight.png')
def social_highlight_png():
    """PNG variant, for previewing the layout."""
    return _serve_highlight_card('PNG')


@app.route('/social/highlight-story.jpg')
def social_highlight_story_jpg():
    """1080x1920 (9:16) story variant of the daily highlight card."""
    return _serve_highlight_card('JPEG', story=True)


@app.route('/social/highlight-story.png')
def social_highlight_story_png():
    """PNG story variant, for previewing the layout."""
    return _serve_highlight_card('PNG', story=True)


# Static rule so it wins over /api/social-card/<region_slug>; Werkzeug ranks
# converter-free rules first, so "highlight" never reaches the region lookup.
@app.route('/api/social-card/highlight')
def social_highlight_meta():
    """Caption + numbers matching /social/highlight.jpg."""
    kind = request.args.get('kind') or None
    key = f'social:highlight:{kind or "auto"}'
    data = cached(key, lambda: _highlight_card_data(kind), ttl=1800)
    if not data:
        resp = jsonify({'error': 'highlight card not published',
                        'reason': _HIGHLIGHT_CARD_LAST_SKIP or 'guard tripped'})
        resp.headers['X-Robots-Tag'] = 'noindex, nofollow'
        return resp, 503
    resp = jsonify({
        'kind': data['kind'],
        'highlight': data['highlight'],
        'date': data['date'],
        'caption': data['caption'],
        'image_url': data['image_url'],
        'image_url_png': data['image_url_png'],
        'story_image_url': data['story_image_url'],
        'stats': {
            'observed': data['observed'],
            'station': data['station'],
            'value': data['value'],
            'unit': data['unit'],
            'n_stations': data['n_stations'],
            'spectrum': bool(data.get('spectrum')),
        },
    })
    resp.headers['X-Robots-Tag'] = 'noindex, nofollow'
    return resp


@app.route('/sw.js')
def service_worker():
    """Serve service worker from root scope."""
    sw_path = os.path.join(app.static_folder, 'sw.js')
    with open(sw_path, 'r') as f:
        content = f.read()
    resp = Response(content, mimetype='application/javascript')
    resp.headers['Service-Worker-Allowed'] = '/'
    resp.headers['Cache-Control'] = 'no-cache'
    return resp


@app.route('/robots.txt')
def robots_txt():
    """Serve robots.txt for search engine crawlers."""
    content = (
        "User-agent: *\n"
        "Allow: /\n"
        "Disallow: /api/\n"
        "\n"
        "Sitemap: https://freesurfforecast.com/sitemap.xml\n"
    )
    return Response(content, mimetype='text/plain')


# Hand-curated higher-priority forecast slugs — well-known surf locations
# with historical search demand. Sitemap gives these priority=0.9 vs the
# long-tail default of 0.6 so Google focuses crawl budget here first.
_PRIORITY_FORECAST_SLUGS = {
    'surf-city-line',
    'wrightsville-beach',
    'kitty-hawk',
    'nags-head-jennettes-pier',
    'hatteras',
    'virginia-beach',
    'manasquan-nj',
    'cocoa-beach-pier-fl',
    'sebastian-inlet-fl',
}


_CONTENT_LASTMOD = None


def _content_lastmod():
    """Date the site's page content actually last changed.

    Every URL previously claimed a lastmod of today, regenerated daily, which
    is false for all but the forecast data and teaches Google to distrust the
    signal entirely -- it discounts lastmod when it proves unreliable. The
    honest answer is when the templates and page-generating code last changed,
    which on a deployed checkout is the deploy.
    """
    global _CONTENT_LASTMOD
    if _CONTENT_LASTMOD is None:
        here = os.path.dirname(os.path.abspath(__file__))
        candidates = [os.path.join(here, f) for f in
                      ('app.py', 'region_pages.py', 'learn_articles.py')]
        tpl = os.path.join(here, 'templates')
        for root, _dirs, files in os.walk(tpl):
            candidates.extend(os.path.join(root, f) for f in files)
        newest = 0
        for path in candidates:
            try:
                newest = max(newest, os.path.getmtime(path))
            except OSError:
                continue
        stamp = newest or time.time()
        _CONTENT_LASTMOD = datetime.fromtimestamp(
            stamp, timezone.utc).strftime('%Y-%m-%d')
    return _CONTENT_LASTMOD


@app.route('/sitemap.xml')
def sitemap_xml():
    """Generate sitemap.xml from location slugs."""
    today = _content_lastmod()

    urls = ['<?xml version="1.0" encoding="UTF-8"?>']
    urls.append('<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">')

    # Root URL — dashboard for default location (Surf City NC)
    urls.append('  <url>')
    urls.append('    <loc>https://freesurfforecast.com/</loc>')
    urls.append(f'    <lastmod>{today}</lastmod>')
    urls.append('    <changefreq>hourly</changefreq>')
    urls.append('    <priority>0.9</priority>')
    urls.append('  </url>')

    # Locations index
    urls.append('  <url>')
    urls.append('    <loc>https://freesurfforecast.com/locations</loc>')
    urls.append(f'    <lastmod>{today}</lastmod>')
    urls.append('    <changefreq>weekly</changefreq>')
    urls.append('    <priority>0.7</priority>')
    urls.append('  </url>')

    # About page
    urls.append('  <url>')
    urls.append('    <loc>https://freesurfforecast.com/about</loc>')
    urls.append(f'    <lastmod>{today}</lastmod>')
    urls.append('    <changefreq>monthly</changefreq>')
    urls.append('    <priority>0.5</priority>')
    urls.append('  </url>')

    # Glossary — SEO topic-cluster anchor
    urls.append('  <url>')
    urls.append('    <loc>https://freesurfforecast.com/glossary</loc>')
    urls.append(f'    <lastmod>{today}</lastmod>')
    urls.append('    <changefreq>monthly</changefreq>')
    urls.append('    <priority>0.6</priority>')
    urls.append('  </url>')

    # FAQ — question-query landing page with FAQPage structured data
    urls.append('  <url>')
    urls.append('    <loc>https://freesurfforecast.com/faq</loc>')
    urls.append(f'    <lastmod>{today}</lastmod>')
    urls.append('    <changefreq>monthly</changefreq>')
    urls.append('    <priority>0.6</priority>')
    urls.append('  </url>')

    # Accuracy report — regenerated every 6h by the verification pipeline
    urls.append('  <url>')
    urls.append('    <loc>https://freesurfforecast.com/accuracy</loc>')
    urls.append(f'    <lastmod>{today}</lastmod>')
    urls.append('    <changefreq>daily</changefreq>')
    urls.append('    <priority>0.6</priority>')
    urls.append('  </url>')

    # Comparison landing pages
    for _cmp in ('surfline', 'magicseaweed'):
        urls.append('  <url>')
        urls.append(f'    <loc>https://freesurfforecast.com/compare/{_cmp}</loc>')
        urls.append(f'    <lastmod>{today}</lastmod>')
        urls.append('    <changefreq>monthly</changefreq>')
        urls.append('    <priority>0.6</priority>')
        urls.append('  </url>')

    # /learn topic cluster — evergreen guides
    urls.append('  <url>')
    urls.append('    <loc>https://freesurfforecast.com/learn</loc>')
    urls.append(f'    <lastmod>{today}</lastmod>')
    urls.append('    <changefreq>monthly</changefreq>')
    urls.append('    <priority>0.7</priority>')
    urls.append('  </url>')
    try:
        from learn_articles import ARTICLES as _LEARN_ARTICLES
        for _a in _LEARN_ARTICLES:
            urls.append('  <url>')
            urls.append(f'    <loc>https://freesurfforecast.com/learn/{_a["slug"]}</loc>')
            urls.append(f'    <lastmod>{today}</lastmod>')
            urls.append('    <changefreq>monthly</changefreq>')
            urls.append('    <priority>0.7</priority>')
            urls.append('  </url>')
    except Exception:
        pass

    # /regions topic cluster — regional landing pages
    urls.append('  <url>')
    urls.append('    <loc>https://freesurfforecast.com/regions</loc>')
    urls.append(f'    <lastmod>{today}</lastmod>')
    urls.append('    <changefreq>monthly</changefreq>')
    urls.append('    <priority>0.7</priority>')
    urls.append('  </url>')
    try:
        from region_pages import REGIONS as _REGIONS
        for _r in _REGIONS:
            urls.append('  <url>')
            urls.append(f'    <loc>https://freesurfforecast.com/regions/{_r["slug"]}</loc>')
            urls.append(f'    <lastmod>{today}</lastmod>')
            urls.append('    <changefreq>monthly</changefreq>')
            urls.append('    <priority>0.7</priority>')
            urls.append('  </url>')
    except Exception:
        pass

    # Location forecast pages. Tiered priority: top spots 0.9, others 0.6.
    # changefreq is hourly since wave-model output refreshes every 6h and
    # JS overlays fresh data on every page load.
    for slug in sorted(LOCATION_BY_SLUG.keys()):
        priority = '0.9' if slug in _PRIORITY_FORECAST_SLUGS else '0.6'
        urls.append('  <url>')
        urls.append(f'    <loc>https://freesurfforecast.com/forecast/{slug}</loc>')
        urls.append(f'    <lastmod>{today}</lastmod>')
        urls.append('    <changefreq>hourly</changefreq>')
        urls.append(f'    <priority>{priority}</priority>')
        urls.append('  </url>')

    urls.append('</urlset>')

    return Response('\n'.join(urls), mimetype='application/xml')


def _compute_confidence(data, cache_key):
    """
    Compute a per-hour forecast confidence score (0-100). Skill decays with
    lead time per operational verification of GFS-Wave / WW3 (r^2 ~0.85 at
    lead=0, ~0.55 at lead=144h), modeled as base * exp(-lead_h / 96).

    Returns dict:
      - score: current-hour confidence (lead=0)
      - source: human-readable source label
      - factors: source/completeness for tooltip
      - per_hour: list of per-row scores (0-100) for sparkline rendering
    """
    source = data.get("source", "Unknown")
    forecast_list = data.get("forecast", [])

    # Base source-quality prior — skill ceiling at lead=0
    if source == "NOMADS":
        base = 0.85
        source_label = "NOMADS GFS-Wave"
    elif source == "GFS-Wave":
        # Same model as NOMADS served, via Open-Meteo's interpolation
        base = 0.8
        source_label = "GFS-Wave (Open-Meteo)"
    elif source == "Open-Meteo":
        base = 0.65
        source_label = "Open-Meteo Marine"
    elif source == "WW3-ERDDAP":
        base = 0.6
        source_label = "NOAA WaveWatch III"
    else:
        base = 0.55
        source_label = source

    # Field completeness (sampled across first 24 forecast hours)
    completeness = 1.0
    if forecast_list:
        check_count = min(24, len(forecast_list))
        if check_count:
            has_wave = sum(1 for e in forecast_list[:check_count]
                           if e.get("wave_height") is not None and e.get("wave_period") is not None)
            has_wind = sum(1 for e in forecast_list[:check_count]
                           if e.get("wind_speed") is not None)
            completeness = (has_wave + has_wind) / (2 * check_count)
    else:
        completeness = 0

    # Per-hour confidence using lead-time decay from "now"
    per_hour = []
    now = datetime.now(timezone.utc)
    for i, entry in enumerate(forecast_list):
        try:
            t = datetime.fromisoformat(entry['time'].replace('Z', '+00:00'))
            lead_hours = max(0, (t - now).total_seconds() / 3600.0)
        except (KeyError, ValueError, AttributeError):
            lead_hours = float(i)  # fallback: assume hourly samples
        lead_decay = math.exp(-lead_hours / 96.0)
        per_hour.append(round(base * lead_decay * completeness * 100))

    current_score = per_hour[0] if per_hour else round(base * completeness * 100)

    return {
        "score": current_score,
        "source": source_label,
        "factors": {
            "source_quality": round(base * 100),
            "completeness": round(completeness * 100),
        },
        "per_hour": per_hour,
    }


# --- Forecast verification / bias correction -------------------------------
# A scheduled workflow (forecast-verification.yml) snapshots the live site's
# forecasts at NDBC buoy locations and scores them against observed wave
# heights, publishing rolling stats to the unprotected verification-data
# branch. The app reads those stats to (a) render /accuracy and (b) nudge
# /api/forecast wave heights by the measured model bias near the request.

VERIFICATION_STATS_URL = os.environ.get(
    'VERIFICATION_STATS_URL',
    'https://raw.githubusercontent.com/ajkammerer93/surf_dash/verification-data/stats.json')
VERIFICATION_STATS_FILE = os.environ.get('VERIFICATION_STATS_FILE')  # local/test override
VERIFICATION_STATS_TTL = 6 * 3600
VERIFICATION_STATS_STALE_MAX = 7 * 24 * 3600

BIAS_CORRECTION_ENABLED = os.environ.get('BIAS_CORRECTION', '1') == '1'
BIAS_MIN_PAIRS = 30          # per lead bin, inside the stats window
BIAS_MAX_STATION_KM = 250    # a buoy's measured bias is only regionally valid
BIAS_MIN_ADJUST_M = 0.05     # don't bother correcting below sensor noise
BIAS_CAP_FRAC = 0.30         # never move a value more than 30%...
BIAS_CAP_ABS_M = 0.60        # ...or 0.6 m, whichever is smaller
BIAS_LEAD_BINS = [(0, 24, '0-24'), (24, 48, '24-48'), (48, 72, '48-72')]


def _fetch_verification_stats():
    try:
        if VERIFICATION_STATS_FILE:
            with open(VERIFICATION_STATS_FILE) as f:
                stats = json.load(f)
        else:
            resp = requests.get(VERIFICATION_STATS_URL, timeout=10)
            if not resp.ok:
                logger.warning(f"Verification stats HTTP {resp.status_code}")
                return None
            stats = resp.json()
        if not isinstance(stats, dict) or 'stations' not in stats:
            return None
        return stats
    except Exception as e:
        logger.warning(f"Verification stats fetch failed: {e}")
        return None


def _get_verification_stats():
    stats = cached('verification:stats', _fetch_verification_stats,
                   ttl=VERIFICATION_STATS_TTL)
    if stats is None:
        stale = _cache_get_stale('verification:stats', VERIFICATION_STATS_STALE_MAX)
        if stale:
            return stale['data']
    return stats


def _nearest_verification_station(stats, lat, lon):
    """(station_id, station_dict, distance_km) of the nearest station with
    any scored pairs, or None if none is within BIAS_MAX_STATION_KM."""
    best = None
    for sid, st in (stats.get('stations') or {}).items():
        if st.get('lat') is None or st.get('lon') is None or not st.get('all'):
            continue
        d = haversine_distance(lat, lon, st['lat'], st['lon'])
        if d <= BIAS_MAX_STATION_KM and (best is None or d < best[2]):
            best = (sid, st, d)
    return best


def _bias_lead_bin(lead_hours):
    if -24 <= lead_hours < 0:
        # Already-elapsed hours shown on the chart: use the shortest-lead
        # correction so there is no visible step at "now".
        return BIAS_LEAD_BINS[0][2]
    for lo, hi, label in BIAS_LEAD_BINS:
        if lo <= lead_hours < hi or (lead_hours == hi and hi == BIAS_LEAD_BINS[-1][1]):
            return label
    return None


def _apply_bias_correction(data, lat, lon):
    """Subtract the locally-measured wave-height bias from forecast entries.

    Gated hard: needs a verification buoy within BIAS_MAX_STATION_KM whose
    lead bin has >= BIAS_MIN_PAIRS scored pairs and a bias above noise, and
    adjustments are capped. Returns a corrected copy (never mutates the
    cached dict — a second request would double-apply) with original values
    kept in wave_height_raw; returns data unchanged when nothing qualifies.
    """
    if not BIAS_CORRECTION_ENABLED:
        return data
    stats = _get_verification_stats()
    if not stats:
        return data
    near = _nearest_verification_station(stats, lat, lon)
    if not near:
        return data
    sid, station, dist_km = near

    adjustments = {}
    n_pairs = 0
    for _, _, label in BIAS_LEAD_BINS:
        agg = (station.get('bins') or {}).get(label)
        if agg and agg.get('n', 0) >= BIAS_MIN_PAIRS and \
                abs(agg.get('bias_m', 0)) >= BIAS_MIN_ADJUST_M:
            adjustments[label] = -agg['bias_m']
            n_pairs += agg['n']
    if not adjustments:
        return data

    now = datetime.now(timezone.utc)
    corrected = dict(data)
    entries = []
    changed = 0
    for entry in data.get('forecast', []):
        wh = entry.get('wave_height')
        label = None
        if wh is not None:
            try:
                t = datetime.fromisoformat(entry['time'].replace('Z', '+00:00'))
                label = _bias_lead_bin((t - now).total_seconds() / 3600.0)
            except (KeyError, ValueError, AttributeError):
                label = None
        adj = adjustments.get(label)
        if adj is None:
            entries.append(entry)
            continue
        cap = min(BIAS_CAP_ABS_M, BIAS_CAP_FRAC * wh)
        adj = max(-cap, min(cap, adj))
        entry = dict(entry)
        entry['wave_height_raw'] = wh
        entry['wave_height'] = round(max(0.0, wh + adj), 2)
        entries.append(entry)
        changed += 1
    if not changed:
        return data

    corrected['forecast'] = entries
    corrected['bias_correction'] = {
        'applied': True,
        'station': sid,
        'station_name': station.get('name', sid),
        'distance_km': round(dist_km, 1),
        'window_days': stats.get('window_days'),
        'n_pairs': n_pairs,
        'adjustments_m': {k: round(v, 3) for k, v in adjustments.items()},
    }
    return corrected


@app.route('/accuracy/stations.csv')
def accuracy_csv():
    """Per-station verification stats as CSV.

    The JSON endpoint is the machine-readable source, but a spreadsheet is
    what a blogger or reporter checking the claim will actually open.
    """
    import csv as _csv
    from io import StringIO
    stats = _get_verification_stats()
    if not stats or not stats.get('stations'):
        return Response('', mimetype='text/csv', status=503)

    buf = StringIO()
    w = _csv.writer(buf)
    w.writerow(['station_id', 'name', 'region', 'lat', 'lon', 'lead_bin',
                'n_pairs', 'bias_m', 'mae_m', 'rmse_m', 'period_by_source'])
    for sid, st in sorted(stats['stations'].items()):
        rows = [('all', st.get('all') or {})]
        rows += sorted((st.get('bins') or {}).items())
        for label, agg in rows:
            if not agg:
                continue
            # Period bias isn't pooled (Open-Meteo's mean period and
            # WW3-ERDDAP's peak period aren't the same quantity, see
            # /accuracy methodology), so this is one JSON blob per source
            # rather than a single column.
            period_by_source = agg.get('period_by_source')
            w.writerow([sid, st.get('name', ''), st.get('region', ''),
                        st.get('lat', ''), st.get('lon', ''), label,
                        agg.get('n', ''), agg.get('bias_m', ''),
                        agg.get('mae_m', ''), agg.get('rmse_m', ''),
                        json.dumps(period_by_source) if period_by_source else ''])

    resp = Response(buf.getvalue(), mimetype='text/csv')
    resp.headers['Content-Disposition'] = \
        'attachment; filename="freesurfforecast-accuracy-stations.csv"'
    resp.headers['Cache-Control'] = 'public, max-age=3600'
    return resp


@app.route('/api/accuracy')
def accuracy_api():
    """Rolling forecast-verification stats (bias/MAE/RMSE vs NDBC buoys)."""
    stats = _get_verification_stats()
    if not stats:
        return jsonify({"error": "Verification stats unavailable."}), 503
    return jsonify(stats)


# Route for the API to get point forecast data
@app.route('/api/forecast')
def forecast():
    """
    Provides weather forecast data for a single point as JSON.
    Accepts optional lat/lon query parameters.
    """
    result = validate_lat_lon()
    if not isinstance(result, tuple) or len(result) != 2 or not isinstance(result[0], float):
        return result
    lat, lon = result

    cache_key = f"forecast:{lat:.4f},{lon:.4f}"
    data = cached(cache_key, lambda: get_point_weather_data(lat, lon))

    if not data:
        # Every wave source failed (Open-Meteo rate limit, NOMADS gap, and a
        # degraded ERDDAP have all overlapped before). Serve the last good
        # response instead of blacking out the dashboard — a stale forecast
        # of tomorrow still beats an error banner.
        stale = _cache_get_stale(cache_key, STALE_FORECAST_MAX_AGE)
        if stale:
            age_h = (time.time() - stale['time']) / 3600
            logger.warning(f"All wave sources down — serving stale forecast for {cache_key} (age {age_h:.1f}h)")
            data = dict(stale['data'])
            data['stale'] = True
            data['fetched_at'] = datetime.fromtimestamp(stale['time'], timezone.utc).isoformat()

    if data:
        data = _apply_bias_correction(data, lat, lon)
        confidence = _compute_confidence(data, cache_key)
        data["confidence"] = confidence
        return jsonify(data)
    else:
        return jsonify({"error": "Could not retrieve weather data."}), 500

# Route for the API to get gridded forecast data
@app.route('/api/map-forecast')
def map_forecast():
    """
    Provides gridded weather forecast data as JSON for a specified bounding box.
    Accepts optional lat/lon query parameters to center the bounding box.
    """
    result = validate_lat_lon()
    if not isinstance(result, tuple) or len(result) != 2 or not isinstance(result[0], float):
        return result
    center_lat, center_lon = result

    # Round to reduce URL length
    center_lat = round(center_lat, 2)
    center_lon = round(center_lon, 2)

    # Create bounding box around center point (±1.5° lat, ±2.0° lon)
    # Gives ~19×25 grid at GFS-Wave 0.16° (NOMADS) or ~7×9 at WW3 0.5° (ERDDAP fallback)
    lat_min, lat_max = center_lat - 1.5, center_lat + 1.5
    lon_min, lon_max = center_lon - 2.0, center_lon + 2.0

    cache_key = f"map:{center_lat},{center_lon}"
    data = cached(cache_key, lambda: get_grid_weather_data(lat_min, lat_max, lon_min, lon_max))

    if data:
        return jsonify(data)

    # Upstream failed (with the breaker open that took milliseconds, not
    # minutes). A day-old local grid still shows the right ocean; mirror the
    # /api/forecast stale contract so the map keeps rendering with an honest
    # timestamp instead of going blank.
    stale_entry = _cache_get_stale(cache_key, BASIN_STALE_MAX_AGE)
    if stale_entry is not None:
        stale = dict(stale_entry['data'])
        stale["stale"] = True
        stale["stale_at"] = datetime.fromtimestamp(
            stale_entry['time'], timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        return jsonify(stale)
    return jsonify({"error": "Could not retrieve gridded weather data."}), 500

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate the great circle distance between two points on earth (in km).
    """
    from math import radians, cos, sin, asin, sqrt
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    km = 6371 * c
    return km

SURFCHEX_MAX_DISTANCE_KM = 160  # ~100 miles

def find_nearest_cameras(lat, lon, count=2):
    """Find the nearest surf cameras to the given coordinates."""
    # Search surf camera catalog
    nearby = []
    for cam in SURFCHEX_CAMERAS:
        if cam.get('disabled'):
            continue
        # Forecast-only spots (no camera) live in the same catalog
        if not cam.get('stream_url') and cam.get('type') != 'link':
            continue
        dist = haversine_distance(lat, lon, cam['lat'], cam['lon'])
        if dist <= SURFCHEX_MAX_DISTANCE_KM:
            cam_type = cam.get('type', 'hls')
            # Per the SurfChex owner's request (June 2026): no embedded
            # playback and no frame grabs — their streams must never be
            # touched. SurfChex cams are link-outs to their site only.
            urls = (cam.get('stream_url') or '') + (cam.get('page_url') or '')
            if 'surfchex' in urls.lower():
                cam_type = 'link'
            entry = {
                'name': cam['name'],
                'type': cam_type,
                'lat': cam['lat'],
                'lon': cam['lon'],
                'distance_km': round(dist, 1),
                'page_url': cam.get('page_url', '')
            }
            if cam_type == 'link':
                entry['url'] = cam.get('page_url', '')
                if cam.get('thumbnail_url'):
                    entry['thumbnail_url'] = cam['thumbnail_url']
            else:
                entry['url'] = cam['stream_url']
            nearby.append(entry)

    # Approved YouTube live cams — official embed player only
    # (privacy-enhanced domain, muted autoplay like the other live streams)
    for cam in YOUTUBE_CAMERAS:
        if cam.get('disabled'):
            continue
        dist = haversine_distance(lat, lon, cam['lat'], cam['lon'])
        if dist <= SURFCHEX_MAX_DISTANCE_KM:
            vid = cam['video_id']
            nearby.append({
                'name': cam['name'],
                'type': 'youtube',
                'lat': cam['lat'],
                'lon': cam['lon'],
                'distance_km': round(dist, 1),
                'url': f'https://www.youtube-nocookie.com/embed/{vid}?autoplay=1&mute=1&playsinline=1&rel=0',
                'page_url': f'https://www.youtube.com/watch?v={vid}',
                'channel': cam.get('channel', '')
            })

    # Playable cams (embedded players) outrank link-outs, even when a
    # link-out is closer — the cam panes should show live video whenever any
    # embeddable stream is in range. Within each group, nearest first. The
    # full ordered list still feeds the panel dropdowns and map markers, so
    # closer link-outs remain one click away.
    PLAYABLE_TYPES = ('hls', 'iframe', 'youtube')
    nearby.sort(key=lambda c: (c['type'] not in PLAYABLE_TYPES, c['distance_km']))
    results = nearby[:count]

    # Windy Webcams API fallback if we don't have enough Surfchex cams
    if len(results) < count:
        windy_key = os.environ.get('WINDY_API_KEY')
        if not windy_key:
            logger.info("Windy fallback skipped: WINDY_API_KEY not set")
        else:
            try:
                needed = count - len(results)
                radius_km = SURFCHEX_MAX_DISTANCE_KM
                resp = requests.get(
                    'https://api.windy.com/webcams/api/v3/webcams',
                    params={
                        'nearby': f'{lat},{lon},{radius_km}',
                        'categories': 'beach',
                        'include': 'images,location,player',
                        'limit': needed
                    },
                    headers={'x-windy-api-key': windy_key},
                    timeout=10
                )
                if not resp.ok:
                    logger.info(f"Windy API returned {resp.status_code}: {resp.text[:200]}")
                else:
                    webcams = resp.json().get('webcams', [])
                    logger.info(f"Windy returned {len(webcams)} webcams")
                    for wc in webcams:
                        loc = wc.get('location', {})
                        wc_lat = loc.get('latitude', 0)
                        wc_lon = loc.get('longitude', 0)
                        dist = haversine_distance(lat, lon, wc_lat, wc_lon)
                        player = wc.get('player', {})
                        embed_url = player.get('day') or player.get('lifetime')
                        if embed_url:
                            wc_id = wc.get('webcamId', '')
                            results.append({
                                'name': wc.get('title', 'Webcam'),
                                'type': 'iframe',
                                'url': embed_url,
                                'distance_km': round(dist, 1),
                                'page_url': f'https://www.windy.com/webcams/{wc_id}' if wc_id else ''
                            })
            except Exception as e:
                logger.warning(f"Windy webcam fallback failed (non-critical): {e}")

    return results

def get_ocean_basin_data(wave_timeouts=(75,), wind_timeouts=(45,)):
    """Global basin: wave store first (RAM, 2-degree gfswave), then ERDDAP.

    With the store synced this returns in well under a second, which turns
    the background basin warmer into a cheap cache refresher and makes the
    post-deploy "warming" window effectively disappear. The ERDDAP body
    below survives as the last resort for a dead artifact pipeline.

    The timeout kwargs exist because the ERDDAP path has two callers with
    opposite needs: the warmer passes (600,)/(240,) because it has all day
    and is the only caller that can outlast a degraded PacIOOS; anything on
    a request thread keeps the tight defaults and relies on the breaker +
    stale cache instead of waiting.
    """
    from_store = _basin_from_wave_store()
    if from_store is not None:
        return from_store
    # WW3 global at 3° effective resolution (stride=6 on native 0.5°)
    # 3-hourly time steps to keep response size under ~30 MB for 512 MB Render tier
    lat_range = "(-77.5):6:(77.5)"
    lon_range = "(0.0):6:(359.5)"
    time_stride = GRID_TIME_STRIDE  # basin only; the local grid is hourly on purpose

    # --- Fetch WW3 wave data (required) ---
    # Retry with progressively older start times to handle ERDDAP model update gaps
    try:
        # These budgets are wall-clock (see _get_json_with_deadline) and
        # sized for ONE host, because there is only one: the mirror list
        # collapsed to pae-paha on 2026-08-25. The request path is protected
        # by the breaker and the stale cache rather than by generous waits.
        wave_json = _fetch_erddap_grid_chain(
            WW3_WAVE_MIRRORS, wave_timeouts,
            variables=["Thgt", "Tper", "Tdir"],
            lat_range=lat_range,
            lon_range=lon_range,
            depth=0,
            time_stride=time_stride,
            label="Ocean basin WW3 waves (global)",
        )
        wave = _parse_erddap_to_grids(wave_json, ["Thgt", "Tper", "Tdir"])
        logger.info(f"  Wave data: {len(wave['times'])} times, {len(wave['lats'])}x{len(wave['lons'])} grid")
    except Exception as e:
        logger.error(f"Error fetching global wave data from ERDDAP: {e}")
        traceback.print_exc()
        return None

    # --- Fetch GFS wind data (optional — degrade gracefully) ---
    wind = None
    try:
        wind_json = _fetch_erddap_grid_chain(
            GFS_WIND_MIRRORS, wind_timeouts,
            variables=["ugrd10m", "vgrd10m"],
            lat_range=lat_range,
            lon_range=lon_range,
            depth=None,
            time_stride=time_stride,
            label="Ocean basin GFS wind (global)",
        )
        wind = _parse_erddap_to_grids(wind_json, ["ugrd10m", "vgrd10m"])
        logger.info(f"  Wind data: {len(wind['times'])} times, {len(wind['lats'])}x{len(wind['lons'])} grid")
    except Exception as e:
        logger.warning(f"Warning: Could not fetch wind data from ERDDAP (continuing without wind): {e}")
        traceback.print_exc()

    # --- Assemble output grids ---
    try:
        wave_dts = [_parse_erddap_time(t) for t in wave['times']]

        # Convert ERDDAP 0–360° lons back to -180..180 for the frontend
        lats = wave['lats']
        lons = [lon - 360 if lon > 180 else lon for lon in wave['lons']]
        lons_360 = wave['lons']

        # Wave grids
        wave_height_out = wave['grids']['Thgt'].copy()
        wave_period_out = wave['grids']['Tper'].copy()
        wave_dir_out = wave['grids']['Tdir'].copy()

        # Interpolate wind using shared helper
        wind_speed_out, wind_dir_out = _interpolate_wind_to_hourly(
            wind, wave_dts, wave['lats'], lons_360
        )

        # Replace NaN with 0 for JSON serialization (land points)
        wave_height_out = np.nan_to_num(wave_height_out, nan=0.0)
        wave_period_out = np.nan_to_num(wave_period_out, nan=0.0)
        wave_dir_out = np.nan_to_num(wave_dir_out, nan=0.0)
        wind_speed_out = np.nan_to_num(wind_speed_out, nan=0.0)
        wind_dir_out = np.nan_to_num(wind_dir_out, nan=0.0)

        formatted_times = [dt.strftime('%Y-%m-%dT%H:%M') + 'Z' for dt in wave_dts]

        return {
            "lats": [float(la) for la in lats],
            "lons": [float(lo) for lo in lons],
            "times": formatted_times,
            **_grid_fields(wave_height_out, wave_period_out, wave_dir_out,
                          wind_speed_out, wind_dir_out),
        }

    except Exception as e:
        logger.error(f"Error processing ocean basin data: {e}")
        traceback.print_exc()
        return None

# Route for ocean basin data
# The two global wind grids are two thirds of the basin payload and they feed
# exactly one thing: the decorative particle animation, and only while the map
# is zoomed out past SWELL_LOCAL_ZOOM. The map opens at zoom 8, where the local
# grid drives the particles instead, so the default visitor downloaded several
# megabytes of wind that was never drawn. They are omitted unless asked for.
BASIN_WIND_FIELDS = ('wind_speed', 'wind_direction')
# Same treatment for the primary swell partition: cached once, filtered off
# the wire until the swell-arrow layer asks (?fields=swell). Groups compose:
# ?wind=1&fields=swell serves both.
BASIN_OPTIONAL_FIELD_GROUPS = {
    'wind': BASIN_WIND_FIELDS,
    'swell': ('swell_height', 'swell_period', 'swell_direction'),
}


@app.route('/api/ocean-basin')
def ocean_basin():
    """
    Provides wave data for the ocean basin around the forecast location.
    Accepts optional lat/lon query parameters.

    Wind is opt-in via ?wind=1. Both shapes are served from the SAME cache entry
    and the same single upstream fetch -- the split is only about what goes on
    the wire, and splitting the fetch as well would double the load on mirrors
    that have already failed once this week.
    """
    result = validate_lat_lon()
    if not isinstance(result, tuple) or len(result) != 2 or not isinstance(result[0], float):
        return result
    center_lat, center_lon = result
    requested = {g for g in request.args.get('fields', '').split(',') if g}
    if request.args.get('wind') == '1':
        requested.add('wind')
    include_wind = 'wind' in requested
    excluded = tuple(f for group, fields in BASIN_OPTIONAL_FIELD_GROUPS.items()
                     if group not in requested for f in fields)

    # This endpoint NEVER fetches upstream on a request thread. The global
    # fetch takes minutes against a degraded PacIOOS, and eight such requests
    # took the whole site down on 2026-08-25 (every thread pinned, /healthz
    # 502). The background warmer is the only writer of this key; requests
    # read whatever it last produced: fresh, then stale up to a day, then an
    # honest fast "warming" answer.
    data = _cache_get_fresh("basin:global", BASIN_CACHE_TTL)
    stale_entry = None
    if data is None:
        # RAM assembly from the wave store is ~0.1s of numpy -- nothing like
        # the minutes-long upstream fetch this endpoint is forbidden from
        # making -- so a cold cache with a warm store serves immediately and
        # the post-deploy "warming" window only exists when BOTH are cold.
        data = _basin_from_wave_store()
        if data is not None:
            size = _deep_size(data)
            with _cache_lock:
                _cache_store("basin:global", data, size)
    if data is None:
        stale_entry = _cache_get_stale("basin:global", BASIN_STALE_MAX_AGE)
        if stale_entry is None:
            # `error` rides along for visitors still running edge-cached JS
            # that predates the warming state — they land in the existing
            # error path instead of rendering an unexpected shape.
            resp = jsonify({"warming": True,
                            "error": "Ocean basin data is warming after a restart."})
            resp.status_code = 503
            resp.headers['Retry-After'] = '60'
            return resp
        data = stale_entry['data']

    result = {k: v for k, v in data.items() if k not in excluded}
    result["center"] = {"lat": round(center_lat, 2), "lon": round(center_lon, 2)}
    result["has_wind"] = include_wind
    if stale_entry is not None:
        result["stale"] = True
        result["stale_at"] = datetime.fromtimestamp(
            stale_entry['time'], timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    return jsonify(result)

# Beyond this, NOAA has no harmonic station covering the point and the nearest
# match is an unrelated body of water.
NON_TIDAL_STATION_KM = 300


# NOAA's station metadata changes rarely and sits on the path of every tide
# request, so it is fetched once a day rather than per call. Ranking candidates
# (below) would otherwise multiply that fetch by the number of retries.
TIDE_STATION_LIST_TTL = 24 * 3600
TIDE_STATION_CANDIDATES = 4
_tide_stations_cache = {"at": 0.0, "stations": []}
_tide_stations_lock = threading.Lock()


def _load_tide_stations():
    """NOAA's tide-prediction station list, cached for a day."""
    now = time.time()
    with _tide_stations_lock:
        if _tide_stations_cache["stations"] and now - _tide_stations_cache["at"] < TIDE_STATION_LIST_TTL:
            return _tide_stations_cache["stations"]
    url = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations.json"
    response = requests.get(url, params={"type": "tidepredictions"}, timeout=15)
    response.raise_for_status()
    stations = response.json().get("stations", [])
    if stations:
        with _tide_stations_lock:
            _tide_stations_cache["stations"] = stations
            _tide_stations_cache["at"] = now
    return stations


# Stretches of coast where the NEAREST station is in a different tidal regime
# than the water the spot faces, with the station to use instead.
#
# ZONES, not points. The first cut of this pinned six exact coordinates and so
# fixed six pins and nothing around them: a dropped pin 500 m up the beach at
# Rodanthe went straight back to Pamlico Sound, and 600 m at Ocean City MD went
# back to Little Assawoman Bay. Most pins are not one of our curated spots, so
# a point fix is barely a fix.
#
# Ranking by distance -- which is what cured the earlier, worse bug of
# considering only Reference stations -- still walks into a bay, sound, ditch or
# creek whenever one sits nearer than the open coast. On a barrier island the
# wrong side is ALWAYS nearer, so distance is not merely imprecise there, it is
# actively misleading, and it fails hardest where the two regimes differ most.
#
# ACCEPTED TRADE: a circle centred on an ocean beach also covers the water
# behind the island, so a pin dropped IN Pamlico Sound gets the ocean station.
# That is the rarer and milder error -- this is a surf app, an ocean beach
# reading sound tides is both commoner and more misleading than the reverse.
#
# A name heuristic was tried and rejected: it read "Smith Creek, Flagler Beach"
# as ocean-side on the word "Beach", and "Indian Rocks Beach (inside)" the same
# way. Every zone below is justified by measured phase and range instead,
# verified against NOAA on 2026-08-30.
TIDE_STATION_ZONES = (
    {
        'label': 'Hatteras Island, ocean side',
        'station': '8654400',          # CAPE HATTERAS FISHING PIER
        'lat': 35.470, 'lon': -75.485, 'radius_km': 28.0,
        # Pamlico Sound is the back side of the island: ~3 h late with 0.11 m
        # of range against the pier's 0.99 m. Peter's Ditch is ~2 h 41 m late.
        # Oregon Inlet is nearer to the north end and agrees on phase to within
        # 5 minutes, but the inlet damps its range (0.74 m vs 1.08 m), so the
        # open-coast pier is the better reference for the whole strip.
        'displaces': ('8653215 Rodanthe Pamlico Sound', "8653951 Peter's Ditch"),
    },
    {
        'label': 'Ocean City MD, ocean beach',
        'station': '8570280',          # OCEAN CITY (FISHING PIER)
        'lat': 38.434, 'lon': -75.052, 'radius_km': 8.0,
        # Little Assawoman Bay is a near-enclosed lagoon behind the barrier:
        # high tide lands 3 h 52 m after the ocean and the range is 0.21 m
        # against the pier's 1.20 m. A sixth of the water movement is the more
        # damaging half of that error. Radius kept tight so it does not reach
        # Bethany Beach DE, whose Indian River Inlet station was not audited.
        'displaces': ('8559957 Little Assawoman Bay',),
    },
    {
        'label': 'Indian Rocks Beach FL, gulf side',
        'station': '8726601',          # Indian Rocks Beach (Coastal)
        'lat': 27.900, 'lon': -82.850, 'radius_km': 5.0,
        # NOAA labels these itself. The "(inside)" station is 0.4 km nearer and
        # runs ~96 min late. Note its range is LARGER (0.617 m vs 0.549 m), so
        # a "biggest range wins" rule would pick the wrong one here -- phase,
        # not amplitude, is what separates them (258 deg vs 212 deg).
        'displaces': ('8726625 Indian Rocks Beach (inside)',),
    },
)


def tide_station_override(target_lat, target_lon):
    """The pinned station id for this position, or None.

    Position-based rather than slug-based on purpose: a dropped pin is not a
    curated spot, and dropped pins are the case the nearest-station rule gets
    wrong most often.
    """
    for zone in TIDE_STATION_ZONES:
        if haversine_distance(target_lat, target_lon,
                              zone['lat'], zone['lon']) <= zone['radius_km']:
            return zone['station']
    return None


def find_nearest_tide_stations(target_lat, target_lon, limit=TIDE_STATION_CANDIDATES):
    """
    Nearest NOAA tide prediction stations, closest first, REGARDLESS of type.

    This used to consider only Reference stations (type='R'), on the assumption
    that Subordinate stations "may not work with the predictions API". That
    assumption is wrong -- subordinate stations serve the same
    product=predictions endpoint -- and it discarded 2,243 of NOAA's 3,499
    stations, 64% of them. The cost was not merely distance: a spot's nearest
    REFERENCE station is often inside an inlet, sound or harbour, which is a
    different tidal regime rather than just a further-away one.

    Measured before the change: 69 of 146 curated spots (47%) had a closer
    station available, median distance 5.6 km -> 2.0 km. Surf City NC was
    reading Hampstead, 17.5 km up the Intracoastal, and ran 28-51 minutes late
    with high tide 0.85 ft low against the ocean pier station 5.6 km away.
    Pipeline, on Oahu's north shore, was being given Ford Island in Pearl
    Harbor -- the south shore, 50 minutes off.

    Distance alone does not predict the error: San Clemente sits 32 km from its
    reference station and is only 2-8 minutes off, because open-coast Pacific
    stations are in phase. The damage concentrates where the nearest reference
    station is in enclosed water.

    Returns a ranked list rather than one station so the caller can fall back if
    NOAA declines to serve the closest one.
    """
    try:
        stations = _load_tide_stations()
        if not stations:
            logger.info("No tide stations found")
            return []

        scored = []
        for station in stations:
            station_lat = station.get("lat")
            station_lon = station.get("lng")
            if station_lat is None or station_lon is None:
                continue
            distance = haversine_distance(target_lat, target_lon, station_lat, station_lon)
            scored.append((distance, {
                "id": station.get("id"),
                "name": station.get("name"),
                "lat": station_lat,
                "lon": station_lon,
                "distance_km": round(distance, 1),
            }))

        scored.sort(key=lambda pair: pair[0])
        ranked = [station for _, station in scored[:limit]]

        # A pinned station is promoted to the front rather than replacing the
        # list, so the distance-ranked candidates stay behind it as fallback:
        # if NOAA declines to serve the pinned one, the caller still has
        # somewhere to go instead of losing tides entirely.
        pinned_id = tide_station_override(target_lat, target_lon)
        if pinned_id:
            pinned = next((st for _, st in scored
                           if str(st["id"]) == str(pinned_id)), None)
            if pinned:
                ranked = [pinned] + [st for st in ranked
                                     if str(st["id"]) != str(pinned_id)]
            else:
                logger.warning(
                    f"Tide override {pinned_id} is not in NOAA's station list; "
                    f"falling back to nearest for {target_lat},{target_lon}")
        return ranked

    except Exception as e:
        logger.error(f"Error finding nearest tide station: {e}")
        traceback.print_exc()
        return []


def find_nearest_tide_station(target_lat, target_lon):
    """The single closest station. Kept for callers that want one answer."""
    candidates = find_nearest_tide_stations(target_lat, target_lon, limit=1)
    return candidates[0] if candidates else None

def _fetch_tide_predictions(station_id, interval):
    """One NOAA predictions call. Returns [] rather than raising on a soft error."""
    today = datetime.now(timezone.utc)
    params = {
        "begin_date": (today - timedelta(days=1)).strftime("%Y%m%d"),
        "end_date": (today + timedelta(days=FORECAST_DAYS)).strftime("%Y%m%d"),
        "station": station_id,
        "product": "predictions",
        "datum": "MLLW",             # Mean Lower Low Water
        "time_zone": "gmt",          # UTC — frontend converts to location timezone
        "units": "metric",
        "format": "json",
        "interval": interval,
    }
    response = requests.get(
        "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter",
        params=params, timeout=15)
    response.raise_for_status()
    return response.json().get("predictions", []) or []


def _tide_reference_station(station_id):
    """The reference station a subordinate station is derived from, or None."""
    try:
        r = requests.get(
            f"https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations/"
            f"{station_id}/tidepredoffsets.json", timeout=15)
        r.raise_for_status()
        return r.json().get("refStationId") or None
    except (requests.exceptions.RequestException, ValueError) as e:
        logger.warning(f"Could not read tide offsets for {station_id}: {e}")
        return None


def _parse_epoch(t):
    return datetime.strptime(t, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc).timestamp()


def _warp_hourly_onto_extremes(shape_hourly, shape_hilo, target_hilo):
    """
    Rebuild an hourly curve for a station that only publishes high/low water.

    Subordinate stations serve interval=hilo but NOT interval=h -- that is what
    the old "may not work with the predictions API" comment was really about,
    and testing hilo alone hides it. So the extremes are NOAA's own numbers for
    the target station, and only the SHAPE between them is borrowed from the
    reference station this one is derived from.

    Each segment between consecutive extremes is mapped onto the target's
    corresponding segment, in time and in height. Borrowing the real shape
    matters on the Pacific, where consecutive extremes are markedly unequal and
    the curve is not a half-cosine. Measured against true hourly data, warping
    a neighbouring station's shape holds worst-case error to 2.5 cm at Newport
    Bay where a half-cosine fit reaches 32.8 cm; on the Atlantic both are small
    (7.6 cm vs 5.2 cm worst case).
    """
    S = [(_parse_epoch(p["t"]), float(p["v"])) for p in shape_hilo]
    T = [(_parse_epoch(p["t"]), float(p["v"])) for p in target_hilo]
    H = [(_parse_epoch(p["t"]), float(p["v"])) for p in shape_hourly]
    pairs = min(len(S), len(T))
    if pairs < 2 or not H:
        return []
    out = []
    for t, hv in H:
        segment = None
        for i in range(pairs - 1):
            if S[i][0] <= t <= S[i + 1][0]:
                segment = i
                break
        if segment is None:
            continue
        s0, s1 = S[segment], S[segment + 1]
        t0, t1 = T[segment], T[segment + 1]
        span = s1[0] - s0[0]
        rise = s1[1] - s0[1]
        time_frac = (t - s0[0]) / span if span else 0.0
        height_frac = (hv - s0[1]) / rise if rise else 0.0
        out.append({
            "time": datetime.fromtimestamp(
                t0[0] + time_frac * (t1[0] - t0[0]), timezone.utc
            ).strftime("%Y-%m-%dT%H:%MZ"),
            "height": round(t0[1] + height_frac * (t1[1] - t0[1]), 3),
        })
    return out


def get_tide_data(station_id):
    """
    Fetches tide prediction data from NOAA CO-OPS API.

    Reference stations publish an hourly series directly. Subordinate stations
    publish only high/low water, so their hourly curve is reconstructed from
    their own extremes plus the shape of their reference station.
    """
    try:
        def _fmt(preds, with_type=False):
            rows = []
            for pred in preds:
                row = {"time": pred["t"].replace(" ", "T") + "Z",
                       "height": float(pred["v"])}
                if with_type:
                    row["type"] = pred["type"]      # "H" for high, "L" for low
                rows.append(row)
            return rows

        # High/low first: it is the product every station serves, and it is
        # what the panel and the chart markers actually read.
        try:
            hilo = _fetch_tide_predictions(station_id, "hilo")
        except (requests.exceptions.RequestException, ValueError) as e:
            logger.warning(f"High/low tide fetch failed for {station_id}: {e}")
            hilo = []

        try:
            hourly = _fetch_tide_predictions(station_id, "h")
        except (requests.exceptions.RequestException, ValueError) as e:
            logger.warning(f"Hourly tide fetch failed for {station_id}: {e}")
            hourly = []

        if hourly:
            return {"hourly": _fmt(hourly), "high_low": _fmt(hilo, True)}

        if not hilo:
            logger.info(f"Station {station_id} served neither hourly nor high/low")
            return None

        ref_id = _tide_reference_station(station_id)
        if ref_id:
            try:
                ref_hourly = _fetch_tide_predictions(ref_id, "h")
                ref_hilo = _fetch_tide_predictions(ref_id, "hilo")
                warped = _warp_hourly_onto_extremes(ref_hourly, ref_hilo, hilo)
                if warped:
                    logger.info(
                        f"Station {station_id} has no hourly series; rebuilt it "
                        f"from its own extremes using reference station {ref_id}")
                    return {"hourly": warped, "high_low": _fmt(hilo, True)}
            except (requests.exceptions.RequestException, ValueError) as e:
                logger.warning(f"Reference station {ref_id} fetch failed: {e}")

        # High/low alone is still the useful half -- the times a surfer reads.
        logger.info(f"Station {station_id}: high/low only, no hourly curve")
        return {"hourly": [], "high_low": _fmt(hilo, True)}

    except requests.exceptions.RequestException as e:
        logger.error(f"Error fetching tide data: {e}")
        traceback.print_exc()
        return None
    except Exception as e:
        logger.error(f"Error processing tide data: {e}")
        traceback.print_exc()
        return None

# Route for the API to get tide data
@app.route('/api/tides')
def tides():
    """
    Provides tide prediction data as JSON for the nearest station to the forecast location.
    Accepts optional lat/lon query parameters.
    """
    result = validate_lat_lon()
    if not isinstance(result, tuple) or len(result) != 2 or not isinstance(result[0], float):
        return result
    target_lat, target_lon = result

    cache_key = f"tides:{target_lat:.4f},{target_lon:.4f}"

    def fetch_tides():
        candidates = find_nearest_tide_stations(target_lat, target_lon)
        if not candidates:
            return None
        nearest = candidates[0]
        # The Great Lakes (and other non-tidal waters) have no NOAA harmonic
        # stations — the nearest match can be an ocean station hundreds of km
        # away whose predictions are meaningless here. Naming it anyway
        # implies a relationship that does not exist: Uluwatu was being told
        # its tides come from Djakarta, 1169 km off. Report the absence and
        # keep the distance only as a diagnostic.
        if nearest.get("distance_km", 0) > NON_TIDAL_STATION_KM:
            logger.info(f"Nearest tide station {nearest['id']} is {nearest['distance_km']} km away — treating as non-tidal")
            return {
                "non_tidal": True,
                "hourly": [],
                "high_low": [],
                "station": None,
                "nearest_station_km": nearest.get("distance_km"),
            }
        # Walk outward if NOAA declines to serve the closest station. Every
        # nearest-station candidate for the curated spots was checked and all
        # 77 served predictions, so this is insurance rather than a known
        # failure -- but a station that silently returns nothing would
        # otherwise take the whole panel down for that spot.
        for station in candidates:
            if station.get("distance_km", 0) > NON_TIDAL_STATION_KM:
                break
            data = get_tide_data(station["id"])
            if data:
                data["station"] = station
                return data
            logger.info(
                f"Tide station {station['id']} ({station['name']}, "
                f"{station['distance_km']} km) returned nothing — trying the next one"
            )
        return None

    data = cached(cache_key, fetch_tides)

    if data:
        return jsonify(data)
    else:
        return jsonify({"error": "Could not retrieve tide data."}), 500

@app.route('/api/webcams')
def webcams():
    result = validate_lat_lon()
    if not isinstance(result, tuple) or len(result) != 2 or not isinstance(result[0], float):
        return result
    lat, lon = result
    cache_key = f"webcams:{lat:.2f},{lon:.2f}"
    cameras = cached(cache_key, lambda: find_nearest_cameras(lat, lon, count=50))
    return jsonify({"cameras": cameras or []})

BUOY_MAX_DISTANCE_KM = 320  # ~200 miles

def find_nearest_buoys(lat, lon, max_km=BUOY_MAX_DISTANCE_KM, count=3):
    """Find the nearest NDBC and CDIP buoys to the given coordinates."""
    candidates = []
    for st in NDBC_STATIONS:
        dist = haversine_distance(lat, lon, st['lat'], st['lon'])
        if dist <= max_km:
            candidates.append({
                'id': st['id'], 'source': 'ndbc',
                'name': st['name'], 'lat': st['lat'], 'lon': st['lon'],
                'distance_km': round(dist, 1)
            })
    for st in CDIP_STATIONS:
        dist = haversine_distance(lat, lon, st['lat'], st['lon'])
        if dist <= max_km:
            candidates.append({
                'id': st['id'], 'source': 'cdip',
                'name': st['name'], 'lat': st['lat'], 'lon': st['lon'],
                'distance_km': round(dist, 1)
            })
    candidates.sort(key=lambda b: b['distance_km'])
    return candidates[:count]


def _fetch_ndbc_observation(station_id):
    """Fetch latest observation from NDBC realtime2 text files."""
    try:
        url = f"https://www.ndbc.noaa.gov/data/realtime2/{station_id}.txt"
        resp = requests.get(url, timeout=15)
        if not resp.ok:
            logger.error(f"  NDBC obs {station_id}: HTTP {resp.status_code}")
            return None
        lines = resp.text.strip().split('\n')
        if len(lines) < 3:
            return None
        # Header row 0 = column names, row 1 = units, row 2+ = data (newest first)
        headers = lines[0].replace('#', '').split()
        data = lines[2].split()
        if len(data) < len(headers):
            return None

        def val(name):
            try:
                idx = headers.index(name)
                v = data[idx]
                if v == 'MM' or v == 'MM.M':
                    return None
                return float(v)
            except (ValueError, IndexError):
                return None

        yr, mo, dy, hr, mn = val('YY'), val('MM'), val('DD'), val('hh'), val('mm')
        time_str = None
        if yr and mo and dy:
            # realtime2 files use 4-digit years despite the "YY" header, but
            # guard against the literal 2-digit form
            year = int(yr) + 2000 if int(yr) < 100 else int(yr)
            time_str = f"{year}-{int(mo):02d}-{int(dy):02d} {int(hr or 0):02d}:{int(mn or 0):02d} UTC"

        return {
            'time': time_str,
            'wave_height': val('WVHT'),
            'dominant_period': val('DPD'),
            'avg_period': val('APD'),
            'wave_direction': val('MWD'),
            'wind_speed': val('WSPD'),
            'wind_direction': val('WDIR'),
            'wind_gust': val('GST'),
            'air_temp': val('ATMP'),
            'water_temp': val('WTMP'),
            'pressure': val('PRES'),
        }
    except Exception as e:
        logger.error(f"  NDBC obs {station_id} error: {e}")
        return None


def _fetch_ndbc_spectrum(station_id):
    """Fetch latest 1D energy spectrum from NDBC realtime2 data_spec file."""
    try:
        url = f"https://www.ndbc.noaa.gov/data/realtime2/{station_id}.data_spec"
        resp = requests.get(url, timeout=15)
        if not resp.ok:
            return None
        lines = resp.text.strip().split('\n')
        if len(lines) < 2:
            return None
        # First data line (after header) has format:
        # YYYY MM DD hh mm  sep_freq  spec_1(freq_1) spec_2(freq_2) ...
        import re
        data_line = lines[1]
        # Extract energy(freq) pairs
        pairs = re.findall(r'([\d.]+)\s*\(([\d.]+)\)', data_line)
        if not pairs:
            return None
        energy = [float(p[0]) for p in pairs]
        frequencies = [float(p[1]) for p in pairs]
        return {'frequencies': frequencies, 'energy': energy}
    except Exception as e:
        logger.error(f"  NDBC spectrum {station_id} error: {e}")
        return None


def _fetch_ndbc_directional(station_id):
    """Fetch mean direction and spread per frequency from NDBC .swdir and .swr1 files."""
    try:
        dir_url = f"https://www.ndbc.noaa.gov/data/realtime2/{station_id}.swdir"
        r1_url = f"https://www.ndbc.noaa.gov/data/realtime2/{station_id}.swr1"
        import re

        dir_resp = requests.get(dir_url, timeout=15)
        r1_resp = requests.get(r1_url, timeout=15)
        if not dir_resp.ok or not r1_resp.ok:
            return None

        def parse_freq_values(text):
            lines = text.strip().split('\n')
            if len(lines) < 2:
                return None, None
            data_line = lines[1]
            pairs = re.findall(r'([\d.]+)\s*\(([\d.]+)\)', data_line)
            if not pairs:
                return None, None
            values = [float(p[0]) for p in pairs]
            freqs = [float(p[1]) for p in pairs]
            return freqs, values

        freqs_d, directions = parse_freq_values(dir_resp.text)
        freqs_r, r1_values = parse_freq_values(r1_resp.text)
        if not freqs_d or not directions:
            return None

        return {
            'frequencies': freqs_d,
            'directions': directions,
            'r1': r1_values or []
        }
    except Exception as e:
        logger.error(f"  NDBC directional {station_id} error: {e}")
        return None


_cdip_dds_cache = {}
_cdip_dds_lock = threading.Lock()

def _cdip_last_index(station_id, dim_name='waveTime'):
    """Get the last valid index for a CDIP OPeNDAP dimension."""
    import re
    with _cdip_dds_lock:
        entry = _cdip_dds_cache.get(station_id)
        fresh = entry and time.time() - entry['t'] <= 900
    if not fresh:
        base = f"https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/realtime/{station_id}p1_rt.nc"
        resp = requests.get(base + ".dds", timeout=10)
        if not resp.ok:
            return None
        with _cdip_dds_lock:
            _cdip_dds_cache[station_id] = {'text': resp.text, 't': time.time()}
    with _cdip_dds_lock:
        text = _cdip_dds_cache[station_id]['text']
    m = re.search(dim_name + r'\s*=\s*(\d+)', text)
    return int(m.group(1)) - 1 if m else None


def _fetch_cdip_observation(station_id):
    """Fetch latest observation from CDIP via OPeNDAP."""
    try:
        last_w = _cdip_last_index(station_id, 'waveTime')
        if last_w is None:
            return None
        last_s = _cdip_last_index(station_id, 'sstTime')
        base = f"https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/realtime/{station_id}p1_rt.nc"
        query = f".ascii?waveHs[{last_w}],waveTp[{last_w}],waveDp[{last_w}],waveTa[{last_w}],waveTime[{last_w}]"
        if last_s is not None:
            query += f",sstSeaSurfaceTemperature[{last_s}]"
        resp = requests.get(base + query, timeout=15)
        if not resp.ok:
            return None
        text = resp.text
        import re

        def extract_val(varname):
            # OPeNDAP format: "varname[1]\nvalue\n" or "varname, value"
            m = re.search(varname + r'(?:\[\d+\])?\s*[\n,]\s*([\d.eE+\-]+)', text)
            if m:
                v = float(m.group(1))
                if v > 900 or v < -900:
                    return None
                return v
            return None

        time_str = None
        m = re.search(r'waveTime\[\d+\]\s*\n\s*([\d.eE+\-]+)', text)
        if m:
            epoch = float(m.group(1))
            # Fill values like 9.999E20 crash fromtimestamp; bound to 1970-2096
            if 0 < epoch < 4e9:
                dt = datetime.fromtimestamp(epoch, timezone.utc)
                time_str = dt.strftime('%Y-%m-%d %H:%M UTC')

        # CDIP serves full float64, so an unrounded sea temperature reaches the
        # page as 28.480011. NDBC publishes the same hull as 28.5; matching its
        # precision keeps the two from looking like disagreeing instruments.
        def rounded(varname, places):
            v = extract_val(varname)
            return None if v is None else round(v, places)

        return {
            'time': time_str,
            'wave_height': rounded('waveHs', 2),
            'dominant_period': rounded('waveTp', 1),
            'wave_direction': rounded('waveDp', 0),
            'avg_period': rounded('waveTa', 2),
            'water_temp': rounded('sstSeaSurfaceTemperature', 1),
            'wind_speed': None,
            'wind_direction': None,
            'wind_gust': None,
            'air_temp': None,
            'pressure': None,
        }
    except Exception as e:
        logger.error(f"  CDIP obs {station_id} error: {e}")
        return None


def _fetch_cdip_spectrum(station_id):
    """Fetch latest 1D energy spectrum from CDIP via OPeNDAP."""
    try:
        last_w = _cdip_last_index(station_id, 'waveTime')
        if last_w is None:
            return None
        # waveFrequency dimension size varies by station; get from DDS
        last_f = _cdip_last_index(station_id, 'waveFrequency')
        if last_f is None:
            return None
        base = f"https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/realtime/{station_id}p1_rt.nc"
        url = base + f".ascii?waveEnergyDensity[{last_w}][0:1:{last_f}],waveFrequency[0:1:{last_f}]"
        resp = requests.get(url, timeout=15)
        if not resp.ok:
            return None
        text = resp.text
        import re

        def parse_cdip_array(text, varname):
            """Extract float array from CDIP OPeNDAP ASCII response."""
            # Find the section starting with varname[N] or varname.varname[N][M]
            # Data is on lines after the header, comma-separated
            # Format: "varname[100]\n0.025, 0.03, ..." or "[0], 0.025, 0.03, ..."
            pattern = varname + r'(?:\.' + varname + r')?\[\d+\](?:\[\d+\])?\s*\n'
            m = re.search(pattern, text)
            if not m:
                return []
            start = m.end()
            # Collect until next blank line or next variable
            remaining = text[start:]
            # Take lines until we hit a blank line or a new variable name
            data_lines = []
            for line in remaining.split('\n'):
                stripped = line.strip()
                if not stripped or (stripped[0].isalpha() and not stripped[0] == 'E'):
                    break
                data_lines.append(stripped)
            data_str = ' '.join(data_lines)
            # Remove array index prefix like "[0],"
            data_str = re.sub(r'\[\d+\],?\s*', '', data_str)
            vals = []
            for s in data_str.split(','):
                s = s.strip()
                if s:
                    try:
                        vals.append(float(s))
                    except ValueError:
                        pass
            return vals

        freq_vals = parse_cdip_array(text, 'waveFrequency')
        energy_vals = parse_cdip_array(text, 'waveEnergyDensity')

        if not freq_vals or not energy_vals:
            return None
        energy_vals = [e if e < 9000 else 0 for e in energy_vals]
        n = min(len(freq_vals), len(energy_vals))
        return {'frequencies': freq_vals[:n], 'energy': energy_vals[:n]}
    except Exception as e:
        logger.error(f"  CDIP spectrum {station_id} error: {e}")
        return None


def _fetch_cdip_directional(station_id):
    """Fetch directional Fourier coefficients from CDIP via OPeNDAP."""
    try:
        last_w = _cdip_last_index(station_id, 'waveTime')
        last_f = _cdip_last_index(station_id, 'waveFrequency')
        if last_w is None or last_f is None:
            return None
        base = f"https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/realtime/{station_id}p1_rt.nc"
        url = (base + f".ascii?waveMeanDirection[{last_w}][0:1:{last_f}],"
               f"waveA1Value[{last_w}][0:1:{last_f}],waveB1Value[{last_w}][0:1:{last_f}],"
               f"waveA2Value[{last_w}][0:1:{last_f}],waveB2Value[{last_w}][0:1:{last_f}],"
               f"waveFrequency[0:1:{last_f}]")
        resp = requests.get(url, timeout=15)
        if not resp.ok:
            return None
        text = resp.text
        import re

        def parse_cdip_dir_array(text, varname):
            """Extract float array from CDIP OPeNDAP ASCII response."""
            pattern = varname + r'(?:\.' + varname + r')?\[\d+\](?:\[\d+\])?\s*\n'
            m = re.search(pattern, text)
            if not m:
                return []
            start = m.end()
            remaining = text[start:]
            data_lines = []
            for line in remaining.split('\n'):
                stripped = line.strip()
                if not stripped or (stripped[0].isalpha() and stripped[0] != 'E' and stripped[0] != 'e'):
                    break
                data_lines.append(stripped)
            data_str = ' '.join(data_lines)
            data_str = re.sub(r'\[\d+\],?\s*', '', data_str)
            vals = []
            for s in data_str.split(','):
                s = s.strip()
                if s:
                    try:
                        vals.append(float(s))
                    except ValueError:
                        pass
            return vals

        frequencies = parse_cdip_dir_array(text, 'waveFrequency')
        directions = parse_cdip_dir_array(text, 'waveMeanDirection')
        a1 = parse_cdip_dir_array(text, 'waveA1Value')
        b1 = parse_cdip_dir_array(text, 'waveB1Value')
        a2 = parse_cdip_dir_array(text, 'waveA2Value')
        b2 = parse_cdip_dir_array(text, 'waveB2Value')

        if not frequencies or not a1:
            return None

        directions = [d if -360 <= d <= 360 else 0 for d in directions]
        n = min(len(frequencies), len(directions), len(a1), len(b1), len(a2), len(b2))
        if n == 0:
            return None

        return {
            'frequencies': frequencies[:n],
            'directions': directions[:n],
            'a1': a1[:n], 'b1': b1[:n],
            'a2': a2[:n], 'b2': b2[:n]
        }
    except Exception as e:
        logger.error(f"  CDIP directional {station_id} error: {e}")
        return None


# Two records within this distance are the same hull listed by both networks.
# Real distinct buoys are never this close; the observed NDBC/CDIP pairs sit
# 11-308 m apart.
SAME_BUOY_KM = 1.0


def _buoy_gap_km(a, b):
    return haversine_distance(a['lat'], a['lon'], b['lat'], b['lon'])


def _same_buoy(candidate, accepted):
    """The already-accepted entry for this hull, if there is one."""
    for other in accepted:
        if _buoy_gap_km(candidate, other) <= SAME_BUOY_KM:
            return other
    return None


def get_buoy_data(lat, lon):
    """Fetch live buoy observations and spectral data for nearest buoys."""
    # Fetch extra candidates since some NDBC stations lack realtime data
    candidates = find_nearest_buoys(lat, lon, count=10)
    if not candidates:
        return {'buoys': [], 'spectrum': None, 'directional': None}

    logger.info(f"Buoy search: {len(candidates)} candidates near ({lat}, {lon})")

    buoys = []
    for buoy in candidates:
        if len(buoys) >= 3:
            break
        if buoy['source'] == 'ndbc':
            obs = _fetch_ndbc_observation(buoy['id'])
        else:
            obs = _fetch_cdip_observation(buoy['id'])
        if obs and obs.get('wave_height') is not None:
            twin = _same_buoy(buoy, buoys)
            if twin:
                # NDBC and CDIP both carry many of the same hulls, and the two
                # records are metres apart with slightly different rounding
                # (0.6 m vs 0.61 m, 178 deg vs 176.9 deg). Listed side by side
                # that reads as two sources disagreeing about the water rather
                # than one buoy reported twice, and it costs a slot that could
                # hold a genuinely different buoy. First one with data wins, so
                # a source being down still leaves the hull represented.
                logger.info(
                    f"  Skipping {buoy['source'].upper()} {buoy['id']} — same hull as "
                    f"{twin['source'].upper()} {twin['id']}, {int(_buoy_gap_km(buoy, twin) * 1000)} m apart")
                continue
            buoy.update(obs)
            buoys.append(buoy)
        else:
            logger.info(f"  Skipping {buoy['source'].upper()} {buoy['id']} (no realtime data)")

    # Fetch spectrum and directional data for each buoy
    for buoy in buoys:
        bid = buoy['id']
        if buoy['source'] == 'ndbc':
            spec = _fetch_ndbc_spectrum(bid)
            dire = _fetch_ndbc_directional(bid)
        else:
            spec = _fetch_cdip_spectrum(bid)
            dire = _fetch_cdip_directional(bid)
        buoy['spectrum'] = spec
        buoy['directional'] = dire

    return {'buoys': buoys}


@app.route('/api/buoys')
def buoys_endpoint():
    result = validate_lat_lon()
    if not isinstance(result, tuple) or len(result) != 2 or not isinstance(result[0], float):
        return result
    lat, lon = result
    cache_key = f"buoys:{lat:.4f},{lon:.4f}"
    data = cached(cache_key, lambda: get_buoy_data(lat, lon))
    if data:
        return jsonify(data)
    else:
        return jsonify({"error": "Could not retrieve buoy data."}), 500


@app.route('/healthz')
def healthz():
    """Liveness probe for the platform health check. Deliberately does nothing.

    It answers "is this process up and serving" and NOTHING else. It must never
    touch an upstream, the cache, or the filesystem, because a health check that
    depends on a third party hands that third party a restart button: NOAA has a
    bad afternoon, the probe fails, and the platform recycles a process that was
    serving cached forecasts perfectly well. /api/health-upstreams is the
    endpoint that asks how the world is, and it is deliberately not this one.

    no-store because a cached liveness answer is worse than none.
    """
    resp = jsonify({'status': 'ok', 'version': APP_VERSION})
    resp.headers['Cache-Control'] = 'no-store'
    return resp


@app.route('/api/health-upstreams')
def health_upstreams():
    """Probe each upstream weather source from this server's vantage point.

    Diagnostic endpoint for incidents: rate limits and egress problems are
    per-IP, so what fails from Render often works from a dev machine and
    vice versa. Cheap probes (~1KB responses, 8s timeouts), cached 60s.

    This probe has now been deceived twice, in opposite directions, and its
    current shape is the synthesis. First (2026-08-24) it asked griddap for
    time[(last)] on an 8s budget -- an expensive query that took 47.8s on a
    server serving its index in 0.55s, so healthy hosts read as dead. The
    fix probed dataset METADATA -- cheap, but served locally even by a host
    that has become a redirect shim, so on 2026-08-25 upwell read "200 in
    0.26s" while 302ing every real data query to a degraded PacIOOS and the
    site was down. The probes now ask for ONE CELL BY INDEX
    (Thgt[0][0][0][0]): it exercises the actual data path, costs no
    time-dimension resolution, cannot 404, finishes in under a second on a
    healthy host -- and a shim answers it with an instant 302, reported
    below as redirects_to instead of a fake 200. Redirects are never
    followed here for the same reason they are never followed in
    _fetch_erddap_grid.
    """
    def _probe_all():
        probes = {
            'open-meteo-marine': lambda: requests.get(
                'https://marine-api.open-meteo.com/v1/marine',
                params={'latitude': 34.43, 'longitude': -77.55,
                        'hourly': 'wave_height', 'forecast_days': 1},
                timeout=8, allow_redirects=False),
            'open-meteo-weather': lambda: requests.get(
                'https://api.open-meteo.com/v1/forecast',
                params={'latitude': 34.43, 'longitude': -77.55,
                        'hourly': 'wind_speed_10m', 'forecast_days': 1},
                timeout=8, allow_redirects=False),
            'erddap-pacioos-ww3': lambda: requests.get(
                'https://pae-paha.pacioos.hawaii.edu/erddap/griddap/ww3_global.json'
                '?Thgt%5B0%5D%5B0%5D%5B0%5D%5B0%5D',
                timeout=8, allow_redirects=False),
            'erddap-upwell-ww3': lambda: requests.get(
                'https://upwell.pfeg.noaa.gov/erddap/griddap/NWW3_Global_Best.json'
                '?Thgt%5B0%5D%5B0%5D%5B0%5D%5B0%5D',
                timeout=8, allow_redirects=False),
            'erddap-coastwatch-gfs': lambda: requests.get(
                'https://coastwatch.pfeg.noaa.gov/erddap/griddap/NCEP_Global_Best.json'
                '?ugrd10m%5B0%5D%5B0%5D%5B0%5D',
                timeout=8, allow_redirects=False),
        }
        results = {}
        for name, fn in probes.items():
            started = time.time()
            try:
                resp = fn()
                entry = {'status': resp.status_code,
                         'seconds': round(time.time() - started, 2)}
                if 300 <= resp.status_code < 400:
                    location = resp.headers.get('Location', '')
                    entry['redirects_to'] = (
                        location.split('/')[2] if '://' in location else location)
                results[name] = entry
            except Exception as e:
                results[name] = {'status': type(e).__name__,
                                 'seconds': round(time.time() - started, 2)}
        results['checked_at'] = datetime.now(timezone.utc).isoformat()
        return results

    # Breaker states are appended LIVE, outside the 60s probe cache -- a
    # breaker that opened 10 seconds ago must not hide behind a cached
    # "closed" for the rest of the minute. Copy before mutating so the
    # cached dict itself is never polluted with a stale snapshot.
    payload = dict(cached('health-upstreams', _probe_all, ttl=60))
    payload['breakers'] = _breaker_snapshot()
    return jsonify(payload)


ORIENTATION_CACHE_TTL = 86400  # 24 hours (coastline doesn't change)

@app.route('/api/beach-orientation')
def beach_orientation():
    result = validate_lat_lon()
    if not isinstance(result, tuple) or len(result) != 2 or not isinstance(result[0], float):
        return result
    lat, lon = result
    cache_key = f"orientation:{lat:.4f},{lon:.4f}"
    data = cached(cache_key, lambda: compute_beach_facing_direction(lat, lon),
                  ttl=ORIENTATION_CACHE_TTL)
    if data:
        return jsonify(data)
    else:
        return jsonify({"error": "Could not determine beach orientation. Location may be too far inland."}), 404


@app.route('/api/swell-narrative')
def swell_narrative():
    """Generate a plain-English narrative about swell origin, type, and trend."""
    result = validate_lat_lon()
    if not isinstance(result, tuple) or len(result) != 2 or not isinstance(result[0], float):
        return result
    lat, lon = result

    cache_key = f"swell-narrative:{lat:.4f},{lon:.4f}"

    def _compute():
        # Reuse cached forecast data
        forecast_key = f"forecast:{lat:.4f},{lon:.4f}"
        raw = cached(forecast_key, lambda: get_point_weather_data(lat, lon))
        if not raw:
            return None
        # Handle both dict ({"forecast": [...]}) and list formats
        data = raw.get('forecast', raw) if isinstance(raw, dict) else raw
        if not data or len(data) < 2:
            return None

        # Extract swell parameters from first entry. Peak period (Tp) can be
        # None when the upstream model didn't resolve a peak — treat as 0 so
        # downstream classification falls through to "wind swell" instead of
        # raising on None comparisons.
        wave_dir = data[0].get('wave_direction')
        wave_period = data[0].get('wave_period') or 0
        wave_height = data[0].get('wave_height') or 0

        # Compass direction label
        compass_dirs = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
                        'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']
        source_label = 'unknown'
        if wave_dir is not None:
            source_label = compass_dirs[round(wave_dir / 22.5) % 16]

        # Swell type classification (3-tier, period-based)
        if wave_period >= 12:
            swell_type = 'Ground swell'
        elif wave_period >= 9:
            swell_type = 'Medium-period swell'
        else:
            swell_type = 'Wind swell'
        is_ground_swell = wave_period >= 12

        # Wave steepness s = 2π·Hs / (g·T²). Distinguishes well-decayed remote
        # swell (low steepness, clean lines) from locally-generated sea (high
        # steepness, choppy) independent of period. Tuned thresholds so the
        # typical 8-10ft @ 13-17s groundswell range (s ≈ 0.005-0.010) lands
        # in 'ground', not 'mixed':
        #   s < 0.008  — ground swell (long-decayed remote energy)
        #   0.008-0.025 — mixed
        #   s >= 0.025 — wind sea / locally generated
        steepness = None
        steepness_class = None
        if wave_period and wave_height and wave_period > 0 and wave_height > 0:
            steepness = (2 * math.pi * wave_height) / (9.81 * wave_period * wave_period)
            if steepness < 0.008:
                steepness_class = 'ground'
            elif steepness < 0.025:
                steepness_class = 'mixed'
            else:
                steepness_class = 'sea'

        # Estimated source distance range using deep-water group velocity
        # Group velocity (m/s) = g*T / (4*pi) ≈ 0.78 * T
        # (Phase velocity is 1.56*T; group velocity is half that in deep water)
        estimated_source_km = None
        source_range_km = None
        if wave_period > 0:
            group_speed_ms = 0.78 * wave_period
            group_speed_kmh = group_speed_ms * 3.6
            near_km = round(group_speed_kmh * 24)   # 1-day travel
            far_km = round(group_speed_kmh * 72)     # 3-day travel
            estimated_source_km = round(group_speed_kmh * 48)  # midpoint for API
            source_range_km = (near_km, far_km)

        # Trend: compare avg wave height of first 24h vs next 24h
        first_24 = [d['wave_height'] for d in data[:24] if d.get('wave_height') is not None]
        next_24 = [d['wave_height'] for d in data[24:48] if d.get('wave_height') is not None]

        trend = 'steady'
        if first_24 and next_24:
            avg_first = sum(first_24) / len(first_24)
            avg_next = sum(next_24) / len(next_24)
            # Only compute trend when waves are meaningful (>0.3m ≈ 1ft)
            if avg_first > 0.3:
                diff_pct = (avg_next - avg_first) / avg_first * 100
                if diff_pct > 15:
                    trend = 'building'
                elif diff_pct < -15:
                    trend = 'fading'

        # Locate the forecast hour with the maximum wave height in the first
        # 72h. NOTE: this is just argmax(Hs) over the forecast — it's NOT a
        # great-circle propagation back-trace from a fetch source. Real
        # swell ETA would detect the leading-edge period rise and compute
        # R = cg(T_arriving) × Δt. Deferred to Phase 4 alongside spectral
        # partitioning. Field is named peak_hour_offset to be honest about
        # what it represents.
        peak_hour_idx = 0
        peak_height = 0
        for idx, d in enumerate(data[:72]):
            h = d.get('wave_height', 0) or 0
            if h > peak_height:
                peak_height = h
                peak_hour_idx = idx

        peak_hour_offset = None
        peak_time_utc = None
        if trend == 'building' and peak_hour_idx > 0:
            peak_hour_offset = peak_hour_idx
            try:
                peak_time = datetime.fromisoformat(data[peak_hour_idx]['time'].replace('Z', '+00:00'))
                peak_time_utc = peak_time.isoformat()
            except (KeyError, ValueError):
                pass

        # Build narrative sentence
        m_to_ft = 3.28084
        height_ft = round(wave_height * m_to_ft, 1)
        parts = []
        parts.append(f"{swell_type} from the {source_label}")
        parts.append(f"at {wave_period:.0f}s period" if wave_period else "")
        if source_range_km and is_ground_swell:
            parts.append(f"originating {source_range_km[0]:,}\u2013{source_range_km[1]:,} km away")
        trend_labels = {'building': 'Building over the next 24h',
                        'fading': 'Fading over the next 24h',
                        'steady': 'Holding steady'}
        parts.append(trend_labels[trend])
        if peak_hour_offset is not None and peak_hour_offset > 1:
            peak_ft = round(peak_height * m_to_ft, 1)
            parts.append(f"Peak {peak_ft}ft in +{peak_hour_offset}h of forecast")
        # Annotate notable period-vs-steepness disagreements; usually they
        # agree, but when they don't it's a signal worth surfacing.
        if is_ground_swell and steepness_class == 'sea':
            parts.append("High steepness despite long period — locally mixed seas")
        elif wave_period and wave_period < 9 and steepness_class == 'ground':
            parts.append("Low steepness despite short period — cleanly organized")
        narrative = '. '.join(p for p in parts if p) + '.'

        result = {
            'narrative': narrative,
            'swell_direction': wave_dir,
            'swell_type': swell_type.lower(),
            'steepness': round(steepness, 4) if steepness is not None else None,
            'steepness_class': steepness_class,
            'is_building': trend == 'building',
            'trend': trend,
            'estimated_source_km': estimated_source_km,
            'peak_hour_offset': peak_hour_offset,
            'peak_time_utc': peak_time_utc,
            'peak_height_ft': round(peak_height * m_to_ft, 1) if peak_height else None
        }

        # Situational-awareness annotations from the wave store's 2-degree
        # analysis fields. Both are OMITTED (never null, never an error) when
        # the store is stale -- the narrative predates the store and must
        # keep working without it. This delivers what the comment above
        # deferred to "Phase 4 alongside spectral partitioning".
        try:
            facing = None
            orientation = cached(
                f"orientation:{lat:.4f},{lon:.4f}",
                lambda: compute_beach_facing_direction(lat, lon),
                ttl=ORIENTATION_CACHE_TTL)
            if orientation:
                facing = orientation.get('beach_facing_direction')
            incoming = _incoming_swells(lat, lon)
            if incoming is not None:
                result['incoming_swells'] = incoming
            potential = _potential_swells(lat, lon, facing)
            if potential is not None:
                result['potential_swells'] = potential
        except Exception as e:
            logger.warning(f"Swell annotations failed (non-critical): {e}")
        return result

    data = cached(cache_key, _compute)
    if data:
        return jsonify(data)
    else:
        return jsonify({"error": "Could not generate swell narrative."}), 500


# How long Cloudflare may hold an API response at the edge. Every value is
# BELOW the server-side TTL for the same data, deliberately: the in-process
# cache is what protects the upstreams, and an edge copy that expires first can
# never outlive the server entry that would have refreshed it.
#
# Why this exists at all: without a Cache-Control header Cloudflare returns
# cf-cache-status: DYNAMIC and passes every request through, so a single
# gunicorn worker was serving the 19.6 MB ocean-basin payload to every visitor
# individually -- about 2.5s of thread time each even on a warm cache, which
# caps the whole site near three visitors a second. Edge caching turns that
# into one origin fetch per location per window.
#
# An endpoint absent from this map gets no header and is therefore NOT cached,
# because the Cloudflare rule is set to "use cache-control header if present,
# bypass cache if not". That is the safe direction: a new endpoint has to opt
# in rather than inherit a default that might be wrong for it.
# /api/health-upstreams is deliberately omitted -- it is the diagnostic reached
# for during an incident, and a cached answer is worse than a slow one.
API_EDGE_TTL = {
    '/api/beach-orientation': 86400,   # coastline does not move
    '/api/accuracy': 1800,             # verification pipeline runs every 6h
    '/api/tides': 1800,                # harmonic predictions, not observations
    '/api/webcams': 1800,
    '/api/ocean-basin': 600,           # the 19.6 MB one; server TTL is 1800
    '/api/map-forecast': 600,
    '/api/forecast': 300,              # server TTL is 900
    '/api/swell-narrative': 300,
    '/api/buoys': 120,                 # live observations, keep it short
}


@app.after_request
def add_cache_headers(response):
    """Add Cache-Control and security headers."""
    if request.path.startswith('/static/'):
        response.headers['Cache-Control'] = 'public, max-age=86400'
    elif response.content_type and 'text/html' in response.content_type:
        response.headers['Cache-Control'] = 'public, max-age=300'
    elif request.path.startswith('/api/') and request.path not in API_EDGE_TTL:
        # Fail closed. Render's edge applies a DEFAULT 120-minute TTL to a 200
        # that carries no Cache-Control, which is the opposite of Cloudflare's
        # bypass-when-absent and inverts what the omission was meant to express.
        # Without this, /api/health-upstreams -- the endpoint reached for during
        # an incident -- would answer with a two-hour-old picture of the world.
        # An endpoint still has to opt in by appearing in API_EDGE_TTL; it just
        # has to opt out explicitly too, now that silence means "cache it".
        response.headers['Cache-Control'] = 'no-store'
    elif request.path in API_EDGE_TTL:
        if response.status_code == 200:
            response.headers['Cache-Control'] = (
                f'public, max-age={API_EDGE_TTL[request.path]}')
        else:
            # Explicit no-store, never silence. This branch used to leave
            # non-200s header-less on the theory the edge would bypass them
            # -- true of Cloudflare, false of Render, which default-caches
            # unheaded responses. An edge-cached 503 "warming" answer would
            # pin the outage for every visitor after the cache had actually
            # warmed. Same silence-disagreement as the fail-closed branch
            # above, applied to errors.
            response.headers['Cache-Control'] = 'no-store'
    # /embed/* must be frameable by third-party sites; everything else
    # keeps clickjacking protection.
    if request.path.startswith('/embed/'):
        frame_ancestors = "frame-ancestors *; "
    else:
        response.headers['X-Frame-Options'] = 'DENY'
        frame_ancestors = ""
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
    response.headers['Permissions-Policy'] = 'camera=(), microphone=(), geolocation=(self)'
    response.headers['Content-Security-Policy'] = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://unpkg.com https://static.cloudflareinsights.com; "
        "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://unpkg.com; "
        "img-src 'self' data: blob: https:; "
        "connect-src 'self' https: blob:; "
        "media-src 'self' https: blob:; "
        "frame-src 'self' https:; "
        + frame_ancestors +
        "font-src 'self' data:; "
        "worker-src 'self' blob:; "
        "manifest-src 'self'; "
        "object-src 'none'; "
        "base-uri 'self'; "
        "form-action 'self'"
    )
    return response


# --- SSR cache warmer --------------------------------------------------
# The /forecast/<slug> SSR summary only includes live conditions when the
# forecast cache is warm for that spot, and crawlers rarely arrive on a
# warm cache. A background thread keeps one representative spot per state
# refreshed so crawler-visible pages carry live data (and the first human
# visitor to those spots gets an instant forecast).
SSR_WARM_ENABLED = os.environ.get('SSR_WARM', '1') == '1'
SSR_WARM_INTERVAL_S = int(os.environ.get('SSR_WARM_INTERVAL', '720'))
_ssr_warmer_started = False
_ssr_warmer_lock = threading.Lock()


def _ssr_warm_slugs():
    """One spot per state, in surf_cameras.json order — broad regional
    coverage without hammering upstreams for all 126 locations."""
    seen = set()
    slugs = []
    for slug, loc in LOCATION_BY_SLUG.items():
        state = loc.get('state')
        if not state or state in seen:
            continue
        seen.add(state)
        slugs.append(slug)
    return slugs


def _ssr_cache_warmer():
    time.sleep(30)  # let the worker finish booting before upstream calls
    slugs = _ssr_warm_slugs()
    logger.info(f"SSR cache warmer running: {len(slugs)} spots every {SSR_WARM_INTERVAL_S}s")
    while True:
        for slug in slugs:
            loc = LOCATION_BY_SLUG.get(slug)
            if not loc:
                continue
            try:
                lat, lon = float(loc['lat']), float(loc['lon'])
                cache_key = f"forecast:{lat:.4f},{lon:.4f}"
                # Refresh when less than ~3 min of freshness remains so the
                # entry never goes cold between passes
                if _cache_get_fresh(cache_key, CACHE_TTL - 180) is None:
                    cached(cache_key, lambda lat=lat, lon=lon: get_point_weather_data(lat, lon))
            except Exception as e:
                logger.warning(f"SSR warmer failed for {slug}: {e}")
            time.sleep(3)  # gentle pacing between spots
        time.sleep(SSR_WARM_INTERVAL_S)


# The basin warmer is the ONLY writer of the basin:global cache entry; the
# /api/ocean-basin request path only ever reads. Rationale is thread
# arithmetic: the global fetch takes minutes against a degraded PacIOOS, and
# with 1 worker x 8 threads, letting requests pay that cost is how the site
# went down on 2026-08-25. One background thread pays it instead, with a
# budget no request could ever be allowed.
#
# BASIN_WARM defaults to SSR_WARM's value, deliberately: the pinned test
# command is `SSR_WARM=0 pytest`, and a warmer gated on its own flag alone
# would start a live PacIOOS fetch inside CI the first time a test touched
# the Flask client. An explicit BASIN_WARM=1/0 still wins.
BASIN_WARM_ENABLED = os.environ.get(
    'BASIN_WARM', os.environ.get('SSR_WARM', '1')) == '1'
# Same inheritance, same reason: SSR_WARM=0 in CI must keep the wave-store
# sync from making live GitHub fetches inside the test suite.
WAVE_SYNC_ENABLED = os.environ.get(
    'WAVE_SYNC', os.environ.get('SSR_WARM', '1')) == '1'
BASIN_WARM_CHECK_S = 60
BASIN_WARM_RETRY_S = 300
BASIN_WARM_WAVE_TIMEOUTS = (600,)
BASIN_WARM_WIND_TIMEOUTS = (240,)


def _basin_cache_warmer():
    time.sleep(15)  # let the worker finish booting before upstream calls
    logger.info("Basin warmer running: refreshing basin:global in the background")
    while True:
        # Refresh when under ~2 min of freshness remain so requests never
        # observe an expired entry during normal operation.
        if _cache_get_fresh('basin:global', BASIN_CACHE_TTL - 120) is not None:
            time.sleep(BASIN_WARM_CHECK_S)
            continue
        result = None
        try:
            # Breaker-exempt: these generous budgets are the only call shape
            # that can SUCCEED against a server that needs 130s+, and its
            # outcome still feeds the breaker — a warmer success is what
            # closes it for everyone else.
            with _breaker_exempt():
                result = get_ocean_basin_data(
                    wave_timeouts=BASIN_WARM_WAVE_TIMEOUTS,
                    wind_timeouts=BASIN_WARM_WIND_TIMEOUTS)
        except Exception as e:
            logger.warning(f"Basin warmer fetch failed: {e}")
        if result is not None:
            # No lock is held during the minutes-long fetch above, and
            # _deep_size walks outside the lock for the same reason cached()
            # does; only the O(1) store runs under _cache_lock.
            size = _deep_size(result)
            with _cache_lock:
                _cache_store('basin:global', result, size)
            logger.info("Basin warmer refreshed basin:global")
            time.sleep(BASIN_WARM_CHECK_S)
        else:
            time.sleep(BASIN_WARM_RETRY_S)


@app.before_request
def _start_background_workers():
    # Started lazily on first request (not at import) so the threads live in
    # the gunicorn worker process, not the preload master.
    global _ssr_warmer_started
    if _ssr_warmer_started:
        return
    if not SSR_WARM_ENABLED and not BASIN_WARM_ENABLED:
        return
    with _ssr_warmer_lock:
        if _ssr_warmer_started:
            return
        _ssr_warmer_started = True
        if SSR_WARM_ENABLED:
            threading.Thread(target=_ssr_cache_warmer, daemon=True, name='ssr-warmer').start()
        if BASIN_WARM_ENABLED:
            threading.Thread(target=_basin_cache_warmer, daemon=True, name='basin-warmer').start()
        if WAVE_SYNC_ENABLED:
            threading.Thread(target=_wave_sync_loop, daemon=True, name='wave-sync').start()


if __name__ == '__main__':
    app.run(debug=True, threaded=True)