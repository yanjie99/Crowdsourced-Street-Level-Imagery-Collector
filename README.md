# Crowdsourced Street-Level Imagery Collector

**Version 1.0.0** · Python 3.11+ · Command: `collect` · Package: `collect-street-imagery`

`collect` gathers street-level imagery from **Mapillary** and **KartaView**, with **OpenStreetMap** context, for any
study area in the world. You give it an area; it finds the captures there, downloads the images you choose, makes
perspective views from 360° panoramas, matches every capture to the road map as it was on the capture date, checks
the result and writes a report. It runs as a local browser app or from the command line, and every step can be
stopped and resumed.

It is the general form of the Singapore descriptor-validation collection (November 2026) and reproduces that
collection exactly (see the [user guide](docs/USER_GUIDE.md#11-verification)).

## Features

- **Any study area**: draw it on a map, upload a GeoJSON boundary, or pick an OpenStreetMap administrative area.
- **Two platforms at once**: Mapillary and KartaView run in parallel lanes, each at its own polite request rate.
- **Panoramas to views**: 360° panoramas become perspective views, and mis-stitched panoramas are flagged.
- **Map matching by date**: each capture is matched to the OSM road network as it was on the capture date (via ohsome API v2).
- **Resumable**: a rerun continues where it stopped, and offline runs can reuse cached responses.
- **Checks and reports**: storage estimates, review screens, and a run report with counts, checks and credits.
- **Safe credential handling**: the Mapillary token is kept in Windows Credential Manager (or `MAPILLARY_TOKEN`), and the ohsome API v2 key is read from `OHSOME_API_KEY` (or `osm.history_api_key`); both are sent only in request headers and masked in logs.

## Install

Download the wheel from the [latest release](../../releases/latest), then:

```bash
python -m venv collect-env
collect-env\Scripts\activate            # on macOS/Linux: source collect-env/bin/activate
pip install collect_street_imagery-1.0.0-py3-none-any.whl
collect --help
```

Or install from source:

```bash
git clone https://github.com/yanjie99/Crowdsourced-Street-Level-Imagery-Collector.git
cd Crowdsourced-Street-Level-Imagery-Collector
pip install -r requirements.txt -c constraints.txt   # exact tested versions (recommended)
pip install .
```

`constraints.txt` pins the library versions the tool was verified with, so a future library release cannot change
the results unnoticed.

## Usage roadmap

### 1. One-time configuration
1. **Set your contact details**: replace `<your name>` and `<your email>` in `platforms.user_agent` (in `collect/defaults.yaml` or per-project in `project.yaml`). Nominatim and other OSM services require a valid contact string.
2. **Store your Mapillary token** (required when Mapillary is enabled):
   - Windows: `collect token set` (saved in Windows Credential Manager)
   - macOS / Linux: `export MAPILLARY_TOKEN="MLY|your_token_here"`
3. **Set your ohsome API v2 key** (required for Step `5c`/`5d` historical OSM map matching; free key from [account.heigit.org](https://account.heigit.org/)):
   ```bash
   export OHSOME_API_KEY="your_heigit_api_key_here"
   ```
   *(Or set `osm.history_api_key` in `project.yaml`.)*
4. **Verify all external services**:
   ```bash
   collect doctor
   ```

### 2. Create a project and run
**Option A — Local browser interface (recommended):**
```bash
collect ui --workspace runs               # opens http://127.0.0.1:8765/
```
From the browser UI you can search or draw a study area, edit settings, run or stop steps, inspect storage estimates, complete interactive review gates (strata selection, mis-stitched panoramas, capture-class overrides), and read the final report.

**Option B — Command line:**
```bash
collect init runs/monaco --place "Monaco"         # create a project for a study area
collect check -p runs/monaco/project.yaml         # preflight validation
collect run all -p runs/monaco/project.yaml       # run every step in order (resumable)
collect status -p runs/monaco/project.yaml        # inspect last run of every step
```

### 3. Pipeline stages
| Stage | Steps | What it produces |
|---|---|---|
| **0 · Setup** | `0a` | Project boundary, derived CRS/timezone/driving side, and MD5-verified dated Geofabrik `.osm.pbf` extract |
| **1 · Harvest** | `1a`–`1i` | Mapillary & KartaView capture/sequence metadata (parallel lanes), OSM road segments, passes, and duplicate-drive detection |
| **2 · Selection** | `2w` or `2a`–`2h` | Captures to download (`whole_area`, `selected_area`, or `strata` with tuning/evaluation split and clock checks) |
| **3 · Download & Views** | `3a`–`3i` | Storage estimate, images & records, 1024 px working copies, 360° panoramas, quality/mis-stitch screening, manifest, travel yaw, and leveled perspective views |
| **5 · OSM Context** | `5a`–`5d` | Drivable ways & junctions, carriageway widths, historical OSM road geometry (ohsome API v2), and capture-date map matching |
| **6 · Checks & Report** | `6a` | File completeness audit, storage vs. budget check, fetch log summary, and `06_checks/report.md` with platform credits |

See the **[user guide](docs/USER_GUIDE.md)** for every setting, output schema, and troubleshooting.
`examples/` holds two complete project files (`singapore.yaml`, `monaco.yaml`).

## Repository layout

| Path | Contents |
|---|---|
| `collect/` | the package: CLI (`cli.py`), configuration, networking, ledger and the pipeline steps (`steps/`) |
| `collect/ui/` | the local browser interface (server and single-page app; Leaflet included) |
| `docs/USER_GUIDE.md` | full user guide |
| `examples/` | example project files |
| `tests/unit/` | unit tests (`python -m pytest`) |
| `tests/verification/` | scripts that compare a rerun with the original Singapore collection |

## Development

```bash
pip install -e ".[test]"
python -m pytest
pip wheel . --no-deps -w dist             # build the wheel
```

Every web address the tool uses is a setting, not code (the `services` block and the platform API URLs in
`defaults.yaml`). If a service moves, change that one line, and run `collect doctor` to confirm.

## Terms of use

- **License**: [PolyForm Noncommercial License 1.0.0](LICENSE). You may use, copy and modify the tool for
  non-commercial purposes; commercial use needs the authors' permission.
- **Academic research only**: the tool is intended for non-commercial academic research.
- **No misuse of data**: do not use the tool or its data to identify, track or profile individuals, to de-blur or
  recover faces, licence plates or other personal information, or for surveillance. Obtain the ethics approval your
  institution requires.
- **Platform terms**: follow each platform's terms. Mapillary does not allow unapproved data mining, unblurring or
  re-identification; heavy KartaView use needs the platform's approval.

## Data credits

Credit the sources in anything you publish: images © Mapillary (CC BY-SA 4.0); images © Grab and KartaView
Contributors (CC BY-SA 4.0); map data © OpenStreetMap contributors (ODbL), with extracts by Geofabrik, history via
ohsome (HeiGIT) and place search by Nominatim. The bundled map library is [Leaflet](https://leafletjs.com/)
(BSD-2-Clause, see `collect/ui/static/leaflet/LICENSE`).

---

© 2026 Crowdsourced Street-Level Imagery (CSI) Capture and Processing, Department of Geography, National University
of Singapore.
