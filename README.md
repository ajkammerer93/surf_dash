# Free Surf Forecast

An open-source, data-forward surf forecast dashboard that aggregates wave, wind, and tide data from NOAA, NDBC, CDIP, and Open-Meteo into an interactive single-page app — plus a topic cluster of evergreen forecasting guides.

**Live:** [freesurfforecast.com](https://freesurfforecast.com/)

**Current version:** v0.11.102

## Dashboard

- **Next 6 Hours Hero** — Always-visible decision window with a **go/no-go verdict** (Go surf / Worth a paddle / Maybe / Skip it) for the current session plus the best upcoming window in the next 48 hours, above hour-by-hour wave height, period, wind, and condition color bars.
- **Swell Map** — One zoom-adaptive map replaces separate basin/local panes. The global swell field renders as a smooth raster (perceptual color ramp, shoreline-masked, single image overlay per timestep — no per-frame vector work); the high-resolution local grid blends over it in the same scale. Zoomed out: swell-direction arrows, the spot's swell-window cone, groundswell arrival rings (1–4 days), and an estimated storm-origin marker. Zoomed in: nearby-spot labels with live heights (click to switch spots), camera markers, and buoy markers — all with hover tooltips. Animated wind particles at every zoom (high-res local wind when zoomed in), paused off-screen and on hidden tabs. Embedded time slider with play/speed controls and a cursor probe that reads out conditions under the pointer.
- **Current Conditions** — Wave height/period/direction, wind, air and water temperature, tide stage, hover direction diagrams, tide sparkline, and a wetsuit recommendation.
- **Wave & Wind Chart** — 16-day time-series (7 days by default, days 8-16 as a lower-confidence outlook) built for at-a-glance reading: hourly stacked bars where height = surf size, the faded cap = wind chop, and the bar color = surf condition (colorblind-validated scale, green offshore → rose blown-out); a wind lane of direction arrows with speeds above the plot; a tide lane with high/low times below it; a swell period + direction row along the bottom; day/night bands; and a rich hover tooltip with a wind/swell direction diagram and per-hour forecast confidence.
- **Buoy Observations** — NDBC and CDIP real-time data with 1D and 2D spectra and a deep-water-buoy caveat beyond 100 km.
- **Surf Cameras** — Nearest webcams with safe DOM-rendered attribution, preferring embeddable live streams over link-outs. YouTube live surf cams (owner-enabled embedding only, official privacy-enhanced player) are curated via a scanner + review pipeline; providers that opt out of embedding (e.g. SurfChex) render as designed link-out cards.
- **Session Planner** — Scored 3-hour windows (0–100) factoring swell direction × beach orientation, period, wind, and tide. The "best window" highlight only appears when a window clears the Good (55+) bar.
- **Any coastline, not just a spot list** — the 145 listed spots are a starting point, not the limit. Drop a pin anywhere on the map and you get the same 16-day wave, wind and swell forecast, plus nearby cams; tides and buoy observations are US-only, since they come from NOAA CO-OPS and NDBC/CDIP.
- **Geolocation** — "Use my location" snaps to the nearest of 145 spots; first-time visitors are offered it on the welcome card, never auto-prompted.
- **Units** — Imperial/metric toggle (ft/mph ↔ m/km·h, °F ↔ °C) across every chart, map, table, and export; scoring is unit-independent.
- **Condition Alerts** — Browser notifications gated on a user-set score threshold (Fair 35+ / Good 55+ / Prime 75+). No email required.
- **Offline** — The service worker serves the last-loaded forecast for up to 24 hours offline, with the staleness badge showing the data's true age.
- **Skill-Level Selector**, **Location Comparison**, **Forecast Export** (ICS + CSV), **Dark/Light theme**, installable **PWA**, responsive mobile layout.

## Content, SEO & Distribution

- **`/forecast/<slug>`** — 145 location pages (East and West Coasts, Gulf, **Great Lakes**, Hawaii, **Puerto Rico**) with unique meta, SSR summaries kept warm by a background cache warmer, and per-location OG images.
- **`/learn`** — 8 long-form forecasting guides; **`/glossary`** — 44 terms with JSON-LD.
- **`/regions/<slug>`** — 16 regional landing pages including Great Lakes, Puerto Rico, Delmarva, New England, South Carolina & Georgia, and the Gulf Coast.
- **`/compare/surfline`**, **`/compare/magicseaweed`** — honest comparison pages for surfers looking for a free alternative.
- **`/embed/<slug>`** — a free iframe-able live forecast card for surf shops and beach-town sites (the only route that permits framing).
- **`/social/daily/<region>.{png,jpg}`** + **`/social/story/<region>.jpg`** + **`/api/social-card/<region>`** — Instagram-ready regional report cards (4:5 feed and 9:16 story) with captions, each carrying the verified 30-day forecast error. `scripts/instagram_publish.py` publishes a feed post and a matching story daily on two schedules, one per coast, so each region lands near its own local dawn.
- **`/accuracy`** — public forecast-verification report: a scheduled pipeline snapshots the site's own forecasts at 21 NDBC buoy locations every 6 hours, scores them against observed wave heights, and publishes rolling 30-day bias/MAE/RMSE stats (raw JSON at `/api/accuracy`). Where a buoy shows a persistent, well-sampled bias, `/api/forecast` automatically applies a capped correction for nearby spots — and always verifies against raw model output so the correction can't mask true model error.
  The claim is auditable rather than asserted: `/accuracy/stations.csv` for per-station stats, and every scored pair is published on the `verification-data` branch alongside the scoring script.
- **`/faq`** — surf-forecasting FAQ with `FAQPage` JSON-LD targeting question queries.
- **Sitemap** with tiered priorities; per-location `TouristAttraction` JSON-LD.

## Data Sources

| Data | Source | Cost |
|---|---|---|
| Wave height, peak period, direction | NOAA GFS-Wave via the [Open-Meteo Marine API](https://open-meteo.com/) (point, 16 days) / NOAA gfswave grib2 from [NODD S3](https://registry.opendata.aws/noaa-gfs-bdp-pds/) (grids), ERDDAP last resort | Free |
| Swell partitions, gridded wind | NOAA gfswave (three partitioned swell trains + surface wind ride in the same files) | Free |
| Wind columns, air temp | [Open-Meteo Weather API](https://open-meteo.com/) with wave-store and ERDDAP fallbacks | Free |
| Tide predictions | [NOAA CO-OPS API](https://tidesandcurrents.noaa.gov/api/) (non-tidal waters flagged; open-coast station preferred over a nearer backwater one) | Free |
| Buoy observations | [NDBC](https://www.ndbc.noaa.gov/) / [CDIP](https://cdip.ucsd.edu/) | Free |
| Surf cameras | Curated YouTube live embeds + [Windy Webcams API](https://api.windy.com/) + provider link-outs | Free tier |
| Coastline data | [OpenStreetMap Overpass API](https://overpass-api.de/), world-atlas land polygons | Free |
| Basemap tiles | [Esri](https://www.esri.com/) World Dark Gray Canvas (base + labels), keyless | Free |
| Reverse geocoding | [Nominatim (OpenStreetMap)](https://nominatim.openstreetmap.org/) | Free |

## Getting Started

### Prerequisites

- Python 3.11+

### Installation

```bash
pip install -r requirements.txt
```

### Run Locally

```bash
python app.py
```

Available at `http://localhost:5000`.

### Run Tests

```bash
pip install -r requirements-dev.txt                    # test-only deps
pytest tests/                                          # full suite (693 tests)
pytest tests/test_seo.py -v                            # SEO/integration tests
pytest tests/test_units.py -v                          # pure-function unit tests
pytest tests/test_failures.py -v                       # mocked upstream-failure tests
python scripts/seo_report.py                           # SEO health report (local)
python scripts/seo_report.py --base-url https://freesurfforecast.com   # live site
```

### Logging

Logs go to stdout via the standard `logging` module. Override level/format with env vars:

```bash
LOG_LEVEL=DEBUG python app.py
```

## Architecture

| File | Purpose |
|---|---|
| `app.py` | Flask backend — API endpoints, SEO routes, OG + social image rendering, SSR cache warmer |
| `templates/index.html` | Dashboard SPA (HTML + embedded JS + CSS, Bootstrap 5 / Chart.js / Leaflet via CDN) |
| `templates/about.html`, `locations.html`, `glossary.html`, `compare*.html`, `embed.html` | Stand-alone pages |
| `templates/learn/{index,article}.html` | `/learn` topic cluster |
| `templates/regions/{index,page}.html` | `/regions` landing pages |
| `learn_articles.py` | Article content as Python dicts |
| `region_pages.py` | Region metadata + spot rosters (16 regions) |
| `surf_cameras.json` | Camera + forecast-only spot catalog → 145 deduped locations |
| `youtube_cams.json` | Approved YouTube live surf cams (embed-enabled streams only) |
| `scripts/youtube_cam_scan.py` | YouTube cam discovery/verify/approve pipeline; a weekly Action keeps one rolling review issue up to date, ranked by how many scans each stream has survived |
| `scripts/forecast_verification.py` | Snapshots the site's own forecasts at NDBC buoys and scores them; publishes to the `verification-data` branch |
| `scripts/seo_audit.py` | Collects CI, site-health, Search Console and Cloudflare metrics into a daily snapshot on the `seo-data` branch |
| `scripts/instagram_publish.py` | Social pipeline publisher (Graph API or dry-run) |
| `tests/` | 693 tests across SEO, pure functions, mocked upstream failures, the ERDDAP breaker and mirror chain, the wave store and artifact builder, storm-watch analysis, grid precision, cache bounds, and the UX/SEO audit collectors |
| `static/sw.js` | Service worker (network-first HTML, 24h offline API fallback) |
| `requirements-dev.txt` | Test-only dependencies, kept out of the runtime install |

### Page Routes

| Route | Purpose |
|---|---|
| `/` | Dashboard (default: Surf City, NC; respects saved location) |
| `/forecast/<slug>` | Dashboard for a specific location (145 slugs) |
| `/locations` | All forecast locations grouped by state |
| `/learn`, `/learn/<slug>` | Learn topic cluster |
| `/glossary` | Surf & oceanography glossary |
| `/regions`, `/regions/<slug>` | Regional landing pages (16 regions) |
| `/compare/surfline`, `/compare/magicseaweed` | Comparison landing pages |
| `/embed/<slug>` | Iframe-able mini forecast card |
| `/social/daily/<region>.png`, `/api/social-card/<region>` | Social report cards |
| `/about` | About page (includes embed-widget docs) |
| `/og/<slug>.png` | Per-location OpenGraph image |
| `/sitemap.xml`, `/robots.txt` | SEO surfaces |
| `/healthz` | Liveness probe for the deploy canary and monitoring (no upstream I/O) |

Old `/?lat=X&lon=Y&name=Z` URLs 301-redirect to `/forecast/<slug>`.

### API Endpoints

| Route | Purpose |
|---|---|
| `GET /api/forecast?lat=&lon=` | Point forecast with per-hour confidence |
| `GET /api/map-forecast?lat=&lon=` | Local gridded data for the Swell Map |
| `GET /api/ocean-basin?lat=&lon=` | Global basin data for the Swell Map |
| `GET /api/tides?lat=&lon=` | 16-day tide predictions (`non_tidal` flag for the Great Lakes) |
| `GET /api/webcams?lat=&lon=` | Nearest cams (with coordinates for map markers) |
| `GET /api/buoys?lat=&lon=` | Buoy observations + spectra |
| `GET /api/beach-orientation?lat=&lon=` | Coastline facing direction |
| `GET /api/swell-narrative?lat=&lon=` | Swell type + origin estimate + narrative |

| `GET /api/health-upstreams` | Diagnostic: probes each weather source from the server's vantage |

All endpoints are stateless with thread-safe, size-bounded TTL caching and stampede protection.

Grid data comes from a **wave data spine** rather than live upstream calls: an hourly GitHub Action decodes NOAA's gfswave grib2 files from NODD S3 into compact float16 npz artifacts on the `wave-data` branch, and a background thread syncs them into RAM. The swell-map endpoints serve numpy slices in well under a second, deploys warm in seconds, and the grib tooling lives only in CI -- the web process needs numpy alone. The zoomed-out basin view is built for situational awareness: partitioned swell trains at the spot ("building toward Thursday"), and a 16-day storm watch that tracks gale systems, filters them by the beach's swell window and a great-circle land-shadow test, and estimates arrival from group velocity.

Upstream failures degrade gracefully behind that: wall-clock-bounded fetches (a drip-feeding server cannot outlive its budget), a per-host circuit breaker that fails calls in microseconds once a host has proven slow-dead, redirect detection (a mirror that 302s data queries is treated as gone, not silently followed), serve-stale on both grid endpoints (up to 24h, flagged `stale_at`), and an honest fast `warming` state when nothing is cached. If every wave source fails at once the point API serves the last good forecast (up to 24h, flagged `stale`) rather than going dark.

### Scheduled jobs

Master is protected, so none of the scheduled jobs commit to it. Each writes to
its own unprotected data branch, which the app or the next run reads back.

| Workflow | Cadence | Writes to |
|---|---|---|
| `forecast-verification.yml` | every 6h | `verification-data` |
| `wave-artifacts.yml` | hourly (builds ~4x/day, on new gfswave cycles) | `wave-data` |
| `social-post.yml` | daily, two schedules by coast | posts to Instagram |
| `seo-audit.yml` | daily | `seo-data` |
| `youtube-cam-scan.yml` | weekly | `cam-data` + the rolling review issue |
| `ux-audit.yml` | daily | `ux-data` |
| `instagram-token-refresh.yml` | monthly | rotates the 60-day token |
| `social-accuracy-post.yml` | weekly, Sun 15:07 UTC | posts the weekly accuracy card |
| `social-highlight-post.yml` | daily 22:07 UTC | posts the daily highlight card |
| `seo-tests.yml` | weekly + on push | — |

`social-accuracy-post.yml` posts a card built from the live verification
stats, and refuses rather than posting when those stats are stale, thin or
malformed - so a live schedule cannot publish a thin week, it just skips one.
Its `dry_run` input still defaults to true, so a stray Run-workflow click shows
the card instead of publishing it.

All three Instagram workflows pass their own cron time to
`scripts/instagram_publish.py` as `--scheduled-utc`. GitHub delivers scheduled
runs late - typically under an hour, but 5-9 hours during the degradation that
began 2026-08-26 - and a run that reads the wall clock instead of its slot
posts the wrong day's region, or none at all when that region belongs to the
other coast's schedule. The same flag drives a dead-hour guard: a post that
would land between 23:00 and 05:00 **in the region's own local time** is
skipped rather than published to a sleeping audience. Manual dispatches are
never gated.

`social-highlight-post.yml` posts the day's most notable buoy reading - biggest
seas, longest swell period or strongest wind, whichever clears its bar - with a
map of where it was measured. Every number on it is an observation rather than a
forecast. It has an editorial floor as well as the usual data guards: a day where
nothing is exceptional is skipped rather than posted. Expect it to skip fairly
often through the summer, when the whole network can sit below the floors for
days at a time.

`seo-audit.yml` collects CI health, sitemap and indexing status, Search
Console figures and Cloudflare RUM, including Core Web Vitals at p75 over
both a 1-day and a 7-day window. Two windows because the site's traffic is
low enough that a 7-day percentile is still mostly pre-change samples the day
after a fix ships, so on its own it reads as a flat line. The timing metrics
arrive in microseconds and are converted on the way in; the keys carry an
`_ms` suffix to say so. Cloudflare's CLS figure is deliberately not treated
as a score - see the note in `collect_web_vitals`.

It also runs a tide-station review queue (`collect_tide_stations`), rotating
15 spots per run so the list turns over in about ten days. A spot assigned a
station in the wrong body of water still returns a complete, plausible tide
curve, so nothing errors and no other check would notice; this one flags the
suspects for a human. It only ever flags - the station-name test behind it is
too crude to pick stations automatically - and it alerts only on findings not
seen before, so a standing backlog does not re-alert daily.

`ux-audit.yml` runs `scripts/ux_audit.py`, which measures the live site with
Playwright at two viewports across six pages and records CLS, LCP, console and
request failures, horizontal overflow, tap-target and font sizes, WCAG contrast,
heading order and image alt gaps, plus a screenshot of each. It records and never
judges; reading the snapshot happens in the review log, issue #28. It runs at
midday rather than overnight on purpose: measured after dark, every screenshot
showed the AFTER DARK badge and black camera panels instead of the site a real
visitor sees.

## Deployment

Self-hosted behind Cloudflare (DNS, CDN, DDoS, free analytics): an LXC container
on a home Proxmox server reached through a Cloudflare Tunnel, so no inbound port
is open. Moved off Render in December 2026. The setup, deploy script, cutover
runbook and rollback notes live in the `surf/` folder of the private homelab repo.

Deploys are pulled, not pushed: a timer in the container checks `master` every
five minutes, builds the new commit into its own release directory, runs the test
suite (`SSR_WARM=0`, as CI does), starts it on a spare port and requires
`/healthz` to report the new `VERSION` and one forecast page to answer 200, then
swaps and restarts. A failure at any step leaves the running version serving.
Python is pinned to 3.11.

```bash
gunicorn app:app --bind 0.0.0.0:$PORT --timeout 180 --workers 1 --threads 8 --preload
```

`--timeout 180` because a multi-source outage can legitimately need ~150 s of
fetch chain (Cloudflare cuts the client at 100 s, but the result still lands in
the cache). `--workers 1` because the response cache is in-process and populated
after fork, so a second worker doubles every cache entry, the SSR warmer and the
upstream load. `--threads 8` because request threads spend nearly all their time
waiting on upstream APIs.

**Edge caching** is a Cloudflare Cache Rule on the zone: eligible for cache, edge
TTL from `Cache-Control` if present, bypass if not. Responses carry
`Cache-Control` per `API_EDGE_TTL`, and any `/api/` path missing from that map
gets `no-store`. The rule lives only in the Cloudflare dashboard, so the daily
SEO audit probes two URLs twice and warns if either comes back `DYNAMIC`.

Security baseline: Content-Security-Policy, X-Frame-Options DENY (except `/embed/*`, which allows framing via `frame-ancestors *`), Referrer-Policy, Permissions-Policy, and SRI hashes on CDN script/style tags.

## Known limitations

- **Tide station selection is distance-ranked, with exceptions.** NOAA's nearest
  station to an ocean beach is often on the other side of a barrier island - a
  sound, lagoon, ditch or ICWW reach - which runs hours late and can carry a
  fraction of the range. A handful of stretches are pinned to the correct
  open-coast station in `TIDE_STATION_ZONES`, and the daily audit queues the
  rest for review, but 66 of 140 tidal spots still sit where the two nearest
  stations disagree by more than 30 minutes. The general fix is to select by
  tidal phase against an open-coast reference; phase is the discriminator, not
  range.
- **Tides and buoy observations are US-only.** They come from NOAA CO-OPS and
  NDBC/CDIP. Waves, wind and swell are global.
- **Core Web Vitals have no field data.** Search Console reports "not enough
  data" for this origin, so the site is not currently assessed on CWV.
  Cloudflare's CLS figure is a rating rather than a score and is deliberately
  not acted on.

## Support

If this site has helped you score a session, you can [buy me a coffee](https://buymeacoffee.com/freesurfforecast) to keep the servers running. The site is and will stay free, no ads, no signup.

## License

MIT.
