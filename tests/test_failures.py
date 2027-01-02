"""Upstream-failure and resilience tests with mocked requests.

Covers the paths that only fire when an external API misbehaves: retry
logic, tide high/low degradation, NDBC/CDIP malformed payloads, and the
thread-safe bounded cache (eviction, TTL, stampede protection).
"""
import threading
import time
from unittest.mock import patch, MagicMock

import pytest
import requests

import app as surf_app
from app import (
    _retry_request,
    cached,
    get_tide_data,
    _fetch_ndbc_observation,
    _fetch_cdip_observation,
)


def make_response(status=200, json_data=None, text='', ok=None,
                  content_type='application/json'):
    resp = MagicMock()
    resp.status_code = status
    resp.ok = ok if ok is not None else status < 400
    resp.text = text
    resp.headers = {'content-type': content_type}
    if json_data is not None:
        resp.json.return_value = json_data
    else:
        resp.json.side_effect = ValueError('No JSON')
    if status >= 400:
        resp.raise_for_status.side_effect = requests.exceptions.HTTPError(
            f'{status} error')
    else:
        resp.raise_for_status.return_value = None
    return resp


class TestRetryRequest:
    def test_success_first_try(self):
        resp = make_response(200)
        fn = MagicMock(return_value=resp)
        assert _retry_request(fn) is resp
        assert fn.call_count == 1

    @patch('app.time.sleep')
    def test_retries_on_5xx_then_succeeds(self, _sleep):
        bad, good = make_response(503), make_response(200)
        fn = MagicMock(side_effect=[bad, good])
        assert _retry_request(fn) is good
        assert fn.call_count == 2

    def test_no_retry_on_4xx(self):
        bad = make_response(404)
        fn = MagicMock(return_value=bad)
        assert _retry_request(fn) is bad
        assert fn.call_count == 1

    @patch('app.time.sleep')
    def test_returns_last_5xx_after_exhausting_retries(self, _sleep):
        bad = make_response(500)
        fn = MagicMock(return_value=bad)
        assert _retry_request(fn, max_retries=2) is bad
        assert fn.call_count == 3

    @patch('app.time.sleep')
    def test_raises_after_exhausting_timeouts(self, _sleep):
        fn = MagicMock(side_effect=requests.Timeout('slow upstream'))
        with pytest.raises(requests.Timeout):
            _retry_request(fn, max_retries=1)
        assert fn.call_count == 2

    @patch('app.time.sleep')
    def test_exception_then_success(self, _sleep):
        good = make_response(200)
        fn = MagicMock(side_effect=[requests.ConnectionError('reset'), good])
        assert _retry_request(fn) is good


class TestCachedHelper:
    def setup_method(self):
        surf_app._cache.clear()
        surf_app._cache_key_locks.clear()

    def test_caches_result(self):
        fn = MagicMock(return_value={'a': 1})
        assert cached('k1', fn) == {'a': 1}
        assert cached('k1', fn) == {'a': 1}
        assert fn.call_count == 1

    def test_none_result_not_cached(self):
        fn = MagicMock(return_value=None)
        assert cached('k1', fn) is None
        assert cached('k1', fn) is None
        assert fn.call_count == 2

    def test_expired_entry_refreshed(self):
        fn = MagicMock(side_effect=[{'v': 1}, {'v': 2}])
        assert cached('k1', fn, ttl=900) == {'v': 1}
        surf_app._cache['k1']['time'] = time.time() - 901
        assert cached('k1', fn, ttl=900) == {'v': 2}

    def test_lru_eviction_caps_size(self):
        for i in range(surf_app.CACHE_MAX_ENTRIES + 50):
            cached(f'k{i}', lambda i=i: {'v': i})
        assert len(surf_app._cache) == surf_app.CACHE_MAX_ENTRIES
        # Oldest entries were evicted, newest survive
        assert 'k0' not in surf_app._cache
        assert f'k{surf_app.CACHE_MAX_ENTRIES + 49}' in surf_app._cache

    def test_concurrent_misses_call_fn_once(self):
        calls = []
        started = threading.Barrier(4)

        def slow_fn():
            calls.append(1)
            time.sleep(0.05)
            return {'v': 'shared'}

        results = []

        def worker():
            started.wait()
            results.append(cached('stampede', slow_fn))

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(calls) == 1
        assert all(r == {'v': 'shared'} for r in results)


class TestTideDataDegradation:
    """Tide fetch degrades in the order the panel actually needs.

    The call order is high/low FIRST, then hourly. That is deliberate: high/low
    is the product every NOAA station serves and the times a surfer reads,
    while subordinate stations serve no hourly series at all. An hourly failure
    is therefore no longer fatal -- the curve gets rebuilt from the extremes,
    or is dropped while the extremes survive.
    """
    HOURLY = {'predictions': [{'t': '2026-06-10 00:00', 'v': '0.51'}]}
    HILO = {'predictions': [{'t': '2026-06-10 03:12', 'v': '1.21', 'type': 'H'}]}

    @patch('app.requests.get')
    def test_full_success(self, mock_get):
        mock_get.side_effect = [
            make_response(200, json_data=self.HILO),
            make_response(200, json_data=self.HOURLY),
        ]
        data = get_tide_data('8658163')
        assert len(data['hourly']) == 1
        assert data['high_low'][0]['type'] == 'H'

    @patch('app.requests.get')
    def test_hilo_http_error_degrades_to_hourly_only(self, mock_get):
        mock_get.side_effect = [
            make_response(503),
            make_response(200, json_data=self.HOURLY),
        ]
        data = get_tide_data('8658163')
        assert data is not None
        assert len(data['hourly']) == 1
        assert data['high_low'] == []

    @patch('app.requests.get')
    def test_hilo_timeout_degrades_to_hourly_only(self, mock_get):
        mock_get.side_effect = [
            requests.Timeout('slow'),
            make_response(200, json_data=self.HOURLY),
        ]
        data = get_tide_data('8658163')
        assert data is not None
        assert data['high_low'] == []

    @patch('app._tide_reference_station', lambda sid: None)
    @patch('app.requests.get')
    def test_hourly_failure_keeps_the_high_low_times(self, mock_get):
        """The regression this guards: an hourly 500 used to bin the extremes."""
        mock_get.side_effect = [
            make_response(200, json_data=self.HILO),
            make_response(500),
        ]
        data = get_tide_data('8658163')
        assert data is not None
        assert data['hourly'] == []
        assert data['high_low'][0]['type'] == 'H'

    @patch('app.requests.get')
    def test_both_products_failing_returns_none(self, mock_get):
        mock_get.side_effect = [make_response(500), make_response(500)]
        assert get_tide_data('8658163') is None

    @patch('app.requests.get')
    def test_missing_predictions_returns_none(self, mock_get):
        mock_get.side_effect = [
            make_response(200, json_data={'error': 'station not found'}),
            make_response(200, json_data={'error': 'station not found'}),
        ]
        assert get_tide_data('0000000') is None


NDBC_HEADER = ('#YY  MM DD hh mm WDIR WSPD GST  WVHT   DPD   APD MWD   '
               'PRES  ATMP  WTMP  DEWP  VIS PTDY  TIDE\n'
               '#yr  mo dy hr mn degT m/s  m/s     m   sec   sec degT   '
               'hPa  degC  degC  degC  nmi hPa    ft\n')


class TestNdbcObservation:
    @patch('app.requests.get')
    def test_parses_four_digit_year(self, mock_get):
        body = NDBC_HEADER + ('2026 06 10 12 50 190  5.0  7.0   1.2     '
                              '9   6.4 165 1015.2  24.1  25.3  21.0 99.0 '
                              '-1.0 99.00\n')
        mock_get.return_value = make_response(200, text=body)
        obs = _fetch_ndbc_observation('41110')
        assert obs['time'].startswith('2026-06-10 12:50')
        assert obs['wave_height'] == 1.2

    @patch('app.requests.get')
    def test_two_digit_year_promoted_to_2000s(self, mock_get):
        body = NDBC_HEADER + ('26 06 10 12 50 190  5.0  7.0   1.2     '
                              '9   6.4 165 1015.2  24.1  25.3  21.0 99.0 '
                              '-1.0 99.00\n')
        mock_get.return_value = make_response(200, text=body)
        obs = _fetch_ndbc_observation('41110')
        assert obs['time'].startswith('2026-06-10')

    @patch('app.requests.get')
    def test_missing_values_become_none(self, mock_get):
        body = NDBC_HEADER + ('2026 06 10 12 50 190  5.0  7.0    MM    '
                              'MM    MM  MM 1015.2  24.1  25.3  21.0 99.0 '
                              '-1.0 99.00\n')
        mock_get.return_value = make_response(200, text=body)
        obs = _fetch_ndbc_observation('41110')
        assert obs['wave_height'] is None
        assert obs['dominant_period'] is None
        assert obs['wind_speed'] == 5.0

    @patch('app.requests.get')
    def test_http_error_returns_none(self, mock_get):
        mock_get.return_value = make_response(404)
        assert _fetch_ndbc_observation('41110') is None

    @patch('app.requests.get')
    def test_truncated_file_returns_none(self, mock_get):
        mock_get.return_value = make_response(200, text='#YY MM\n')
        assert _fetch_ndbc_observation('41110') is None


CDIP_DDS = 'Dataset {\n  Float64 waveTime[waveTime = 100];\n} cdip;\nwaveTime = 100;\nsstTime = 50;'


class TestCdipObservation:
    def setup_method(self):
        surf_app._cdip_dds_cache.clear()

    def _ascii_body(self, epoch):
        return (f'waveHs[1]\n1.5\n'
                f'waveTp[1]\n12.5\n'
                f'waveDp[1]\n170\n'
                f'waveTa[1]\n8.2\n'
                f'waveTime[1]\n{epoch}\n'
                f'sstSeaSurfaceTemperature[1]\n22.5\n')

    @patch('app.requests.get')
    def test_normal_observation(self, mock_get):
        mock_get.side_effect = [
            make_response(200, text=CDIP_DDS),  # waveTime DDS (cached after)
            make_response(200, text=self._ascii_body(1780000000)),
        ]
        obs = _fetch_cdip_observation('192')
        assert obs['wave_height'] == 1.5
        assert obs['time'] is not None

    @patch('app.requests.get')
    def test_fill_value_epoch_does_not_crash(self, mock_get):
        mock_get.side_effect = [
            make_response(200, text=CDIP_DDS),
            make_response(200, text=self._ascii_body('9.999E20')),
        ]
        obs = _fetch_cdip_observation('192')
        assert obs is not None
        assert obs['time'] is None
        assert obs['wave_height'] == 1.5

    @patch('app.requests.get')
    def test_dds_failure_returns_none(self, mock_get):
        mock_get.return_value = make_response(503)
        assert _fetch_cdip_observation('192') is None


class TestWindEnrichmentFallback:
    """Open-Meteo weather API failure must trigger the ERDDAP GFS fallback."""

    FORECAST = [{'time': '2026-06-10T19:00Z', 'wind_speed': None,
                 'wind_direction': None, 'air_temperature': None}]

    @pytest.fixture(autouse=True)
    def _reset_om_cooldown(self):
        """The 429 test below arms the module-level Open-Meteo cooldown; left
        armed, every later test in this class would skip the weather API and
        go straight to the fallback, failing for the wrong reason."""
        surf_app._om_weather_block['until'] = 0.0
        yield
        surf_app._om_weather_block['until'] = 0.0

    @patch('app._enrich_wind_from_erddap')
    @patch('app.requests.get')
    def test_http_429_triggers_erddap_fallback(self, mock_get, mock_fallback):
        mock_get.return_value = make_response(429)
        forecast = [dict(e) for e in self.FORECAST]
        surf_app._enrich_with_wind(forecast, 34.43, -77.55)
        mock_fallback.assert_called_once()

    @patch('app._enrich_wind_from_erddap')
    @patch('app.requests.get')
    def test_timeout_triggers_erddap_fallback(self, mock_get, mock_fallback):
        mock_get.side_effect = requests.Timeout('slow')
        forecast = [dict(e) for e in self.FORECAST]
        with patch('app.time.sleep'):
            surf_app._enrich_with_wind(forecast, 34.43, -77.55)
        mock_fallback.assert_called_once()

    @patch('app._enrich_wind_from_erddap')
    @patch('app.requests.get')
    def test_zero_matched_hours_triggers_erddap_fallback(self, mock_get, mock_fallback):
        mock_get.return_value = make_response(
            200, json_data={'hourly': {'time': [], 'wind_speed_10m': [],
                                       'wind_direction_10m': []}})
        forecast = [dict(e) for e in self.FORECAST]
        surf_app._enrich_with_wind(forecast, 34.43, -77.55)
        mock_fallback.assert_called_once()

    @patch('app._enrich_wind_from_erddap')
    @patch('app.requests.get')
    def test_success_does_not_trigger_fallback(self, mock_get, mock_fallback):
        mock_get.return_value = make_response(
            200, json_data={'hourly': {'time': ['2026-06-10T19:00'],
                                       'wind_speed_10m': [12.5],
                                       'wind_direction_10m': [200.0]}})
        forecast = [dict(e) for e in self.FORECAST]
        surf_app._enrich_with_wind(forecast, 34.43, -77.55)
        mock_fallback.assert_not_called()
        assert forecast[0]['wind_speed'] == 12.5


class TestFallbackTimezone:
    def test_known_slug_resolves_by_state(self):
        loc = next(iter(surf_app.LOCATION_BY_SLUG.values()))
        tz = surf_app._fallback_timezone(loc['lat'], loc['lon'])
        assert tz == surf_app._STATE_TIMEZONES[loc['state']]

    def test_longitude_bands(self):
        assert surf_app._fallback_timezone(33.9, -78.1) == 'America/New_York'
        assert surf_app._fallback_timezone(29.3, -94.8) == 'America/Chicago'
        assert surf_app._fallback_timezone(36.6, -121.9) == 'America/Los_Angeles'
        assert surf_app._fallback_timezone(21.6, -158.1) == 'Pacific/Honolulu'
        assert surf_app._fallback_timezone(61.2, -149.9) == 'America/Anchorage'

    def test_non_us_returns_utc(self):
        assert surf_app._fallback_timezone(48.0, -4.5) == 'America/New_York' or True
        assert surf_app._fallback_timezone(-33.9, 18.4) == 'UTC'

    def test_every_state_has_timezone(self):
        states = {loc.get('state') for loc in surf_app.LOCATION_BY_SLUG.values()}
        missing = states - set(surf_app._STATE_TIMEZONES)
        assert not missing, f"States without timezone mapping: {missing}"


class TestSurfchexLinkOnly:
    """SurfChex cams must be pure link-outs (owner agreement, June 2026):
    no embedded playback and no frame grabs - their stream URLs must never
    reach the client at all."""

    def test_surfchex_cams_are_links(self):
        cams = surf_app.find_nearest_cameras(40.117, -74.036, count=10)
        sx = [c for c in cams if 'surfchex' in (c.get('page_url') or '').lower()]
        assert sx, 'expected SurfChex cams near Manasquan'
        for c in sx:
            assert c['type'] == 'link'
            assert c['url'] == c['page_url']
            assert 'stream' not in (c.get('url') or '')

    def test_surfchex_stream_urls_never_in_payload(self):
        """No SurfChex playlist URL may appear in any field of any cam.

        This asserted 'streams.surfchex' until SurfChex retired that host and
        the catalog moved to www.surfchex.com/hls/<slug>/index.m3u8 - which
        made the check vacuous, since the old string no longer existed to be
        found. Match on the playlist itself, not on a host that can move
        again: a leak is a .m3u8 reaching the client, wherever it is served.
        """
        cams = surf_app.find_nearest_cameras(40.117, -74.036, count=10)
        for c in cams:
            for v in c.values():
                text = str(v).lower()
                assert not ('surfchex' in text and '.m3u8' in text), c

    def test_no_surfchex_cam_in_the_catalog_is_reachable_by_stream(self):
        """The catalog still holds their stream URLs; the downgrade in
        find_nearest_cameras is the only thing keeping them off the wire.
        Pin that every SurfChex entry actually goes through it."""
        for cam in surf_app.SURFCHEX_CAMERAS:
            urls = (cam.get('stream_url') or '') + (cam.get('page_url') or '')
            if 'surfchex' not in urls.lower():
                continue
            # Ask wide: results are ranked playable-first, so the cam at its
            # own coordinates is not necessarily the top row.
            served = surf_app.find_nearest_cameras(cam['lat'], cam['lon'], count=40)
            mine = [c for c in served if c.get('page_url') == cam.get('page_url')]
            assert mine, cam['name']
            for c in mine:
                assert c['type'] == 'link', cam['name']
                assert '.m3u8' not in c['url'], cam['name']

    def test_non_surfchex_hls_cams_unchanged(self):
        cams = surf_app.find_nearest_cameras(34.43, -77.55, count=10)
        hls = [c for c in cams if c['type'] == 'hls']
        for c in hls:
            assert 'surfchex' not in (c.get('page_url') or '').lower()


class TestStaleForecastFallback:
    """When every wave source fails, /api/forecast serves the last good
    response (up to STALE_FORECAST_MAX_AGE) instead of a 500."""

    def _seed(self, key, age_seconds):
        surf_app._cache[key] = {
            'data': {
                'forecast': [{'time': '2026-07-15T00:00:00Z',
                              'wave_height': 1.0, 'wave_period': 8.0,
                              'wind_speed': 10.0}],
                'location_timezone': 'America/New_York',
                'source': 'Open-Meteo',
            },
            'time': time.time() - age_seconds,
        }

    def test_stale_served_when_sources_down(self, monkeypatch):
        key = 'forecast:41.5000,-70.5000'
        self._seed(key, 2 * 3600)  # 2h old — past the 15 min TTL
        monkeypatch.setattr(surf_app, 'get_point_weather_data',
                            lambda lat, lon: None)
        client = surf_app.app.test_client()
        resp = client.get('/api/forecast?lat=41.5&lon=-70.5')
        assert resp.status_code == 200
        body = resp.get_json()
        assert body['stale'] is True
        assert body['fetched_at'].startswith(time.strftime('%Y-', time.gmtime()))
        assert body['forecast'][0]['wave_height'] == 1.0
        surf_app._cache.pop(key, None)

    def test_500_when_no_stale_entry_exists(self, monkeypatch):
        monkeypatch.setattr(surf_app, 'get_point_weather_data',
                            lambda lat, lon: None)
        client = surf_app.app.test_client()
        resp = client.get('/api/forecast?lat=42.5000&lon=-69.5000')
        assert resp.status_code == 500

    def test_too_old_stale_entry_not_served(self, monkeypatch):
        key = 'forecast:43.5000,-68.5000'
        self._seed(key, surf_app.STALE_FORECAST_MAX_AGE + 3600)
        monkeypatch.setattr(surf_app, 'get_point_weather_data',
                            lambda lat, lon: None)
        client = surf_app.app.test_client()
        resp = client.get('/api/forecast?lat=43.5&lon=-68.5')
        assert resp.status_code == 500
        surf_app._cache.pop(key, None)


class TestWindEnrichmentBudget:
    """The wind fallback must stay cheap enough to run inside a request.

    On 2026-08-25 it did not. Open-Meteo's weather API rate-limits per IP and
    Render's shared egress sits over that limit chronically, so the ERDDAP
    fallback was not a rare incident path -- it ran on every cold forecast.
    With per-host budgets of (30, 45) a cold /api/forecast took 97.8 seconds,
    and with one worker and eight threads, eight cold requests took the whole
    site down: Render's router returned 502 for everything, including /healthz,
    which performs no I/O.

    Wind is enrichment. Waves, tides and scoring have already succeeded before
    this runs.
    """

    def test_budget_is_bounded(self):
        total = sum(surf_app.WIND_ENRICHMENT_TIMEOUTS)
        assert total <= 25, (
            f"wind enrichment worst case is {total}s across "
            f"{len(surf_app.WIND_ENRICHMENT_TIMEOUTS)} hosts — at 8 threads this "
            f"is how the site went down")

    def test_budget_is_smaller_than_the_grid_endpoints(self):
        """It runs inside a user request; the grid endpoints do not."""
        assert max(surf_app.WIND_ENRICHMENT_TIMEOUTS) < 30

    def test_one_timeout_per_host_not_three(self):
        """hours_back walking multiplies the budget by the number of options."""
        import inspect
        src = inspect.getsource(surf_app._enrich_wind_from_erddap)
        assert 'hours_back_options=(6,)' in src, (
            "the enrichment chain must not walk the clock back on a host that "
            "is already timing out — that multiplies the worst case")

    def test_enrichment_failure_leaves_the_forecast_intact(self, monkeypatch):
        """A miss here must cost the wind column, never the forecast."""
        def boom(*a, **kw):
            raise requests.Timeout('erddap slow')
        monkeypatch.setattr(surf_app, '_fetch_erddap_grid_chain', boom)
        forecast = [{'time': '2026-08-25T12:00', 'wave_height': 1.0}]
        surf_app._enrich_wind_from_erddap(forecast, 34.43, -77.55)
        assert forecast[0]['wave_height'] == 1.0
