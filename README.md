# Eixos Verds — residential accessibility replication

Replication code and processed inputs for:

> *The geography of residential access after a permanent mid-grid cut: Barcelona's Eixos Verds*

Solo author: Seshadri Naik Moode.

## What this repo contains

- OSM fetch / graph build (`03_network/working/`)
- Accessibility scripts (`04_accessibility/working/`)
- Incidence tables (`05_incidence/`)
- Figure script (`06_manuscript/working/make_manuscript_figures.py`)
- Compressed municipal OSM extract (`osm_highways_barcelona.json.gz`)
- Census / neighbourhood inputs under `02_inventory/`

Large NetworkX pickles (`walk.pkl`, `car_*.pkl`) are **not** hosted (regenerate with `build_graphs.py`).

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
# decompress OSM if needed, then:
python 03_network/working/build_graphs.py
python 04_accessibility/working/compute_access.py
python 05_incidence/working/make_incidence.py
```

Open Data BCN *padró* / section geometries and OSM remain subject to their own licences (ODbL for OSM).
