"""Standalone builder: NYC TLC taxi-zone adjacency -> graph.npz for nyc_taxi.

Not imported by the benchmark itself -- same convention as
scripts/build_knn_graph.py: a one-off/offline tool producing the graph.npz
configs/dataset/nyc_taxi.yaml's ``graph.path`` then points at.

Background
----------
UrbanGPT's own NYC-taxi release (HKUDS/UrbanGPT, KDD'2024 -- the source of
data/nyc_taxi/all_nyc_taxi_263x105216x2.npz) ships **no adjacency matrix at
all**: UrbanGPT's own ST-Encoder runs with ``gcn_true=False`` /
``buildA_true=False`` (confirmed from its source, urbangpt/model/st_layers/
ST_Encoder.conf) -- it never does any graph message-passing, so it never
needed one. This repo's GNN models do, so one has to be built from scratch.

The 263 "zones" in that npz are NOT a uniform grid (unlike nyc_bike/
nyc_crime's native 46x47 array) -- they are real, irregularly-shaped NYC TLC
taxi zones. This was confirmed two ways:
  1. UrbanGPT's own auxiliary POI-lookup metadata (HuggingFace
     bjdwh/UrbanGPT_ori_stdata's st_data/rz_map/zone_region_map_meta.json)
     rasterizes each zone onto a shared ~1km city-wide grid (only 46 distinct
     lat values / 46 distinct lon values across all zones -- the same 46
     seen in nyc_bike's native 46x47 shape) and records which of that grid's
     cells fall inside the zone's real boundary. Cell counts per zone range
     0-21 (mean 3.1) and bounding boxes vary from a single point up to
     ~4km x 9km -- inconsistent with a uniform grid, consistent with real,
     very differently-sized zone polygons (tiny in dense Manhattan, huge in
     Staten Island).
  2. 30 of the 263 zones have ZERO recorded raster cells in that file at all
     (their real polygon is too small/narrow to contain even one ~1km grid
     cell's center point -- e.g. bridge/tunnel zones). That ruled out
     building the graph from this file alone, since every npz row needs a
     usable coordinate.

This script instead uses the NYC TLC's own official taxi zone shapefile
(the actual source of the "263 zones" concept), which has no such gaps.

Zone-numbering correspondence (load_nyc_taxi assigns ids ``taxi_0 ..
taxi_262`` in raw npz row order, i.e. ``taxi_i`` = row i):

    UrbanGPT zone key (1-based, as used by its own
    instruction_generate/instruction_generate.py::region_decode_ori, which
    does ``region_idx + 1`` before indexing its POI-lookup JSON by that
    string) == the NYC TLC's own ``LocationID`` (1-based, 263 valid zones --
    the official taxi_zone_lookup.csv has 265 rows, but IDs 264/265 are the
    "Unknown"/"N/A" placeholders, leaving exactly 263 real zones).

Confirmed by geography, not just the matching count: cross-checking the
first several zones' centroids computed from UrbanGPT's own (incomplete)
raster file against the official shapefile's centroids for the same
LocationID lines up to within ~150-700m every time (e.g. zone 1 / LocationID
1 = Newark Airport in both; zone 5 / LocationID 5 = Staten Island's "Arden
Heights" in both). So: ``taxi_{i}`` (npz row i, 0-based) <-> official TLC
``LocationID == i + 1``.

What this script does
----------------------
1. Downloads (if not already present) the TLC's own:
     - taxi_zones.zip (zone polygon shapefile, EPSG:2263 -- NY State Plane,
       feet -- a projected CRS, safe to compute centroids directly in)
     - taxi_zone_lookup.csv (LocationID -> borough/zone name, used only for
       the printed sanity-check table, not for the graph itself)
   from https://d37ci6vzurychx.cloudfront.net/misc/ (the same stable URL
   prefix used throughout NYC TLC's own trip-record-data documentation).
2. Reads the shapefile, computes each zone's polygon centroid **in the
   projected CRS** (EPSG:2263) -- not after reprojecting to lat/lon first,
   which geopandas/shapely would otherwise warn is geometrically distorted
   for an irregular/elongated polygon -- then reprojects just the resulting
   centroid *points* to WGS84 (EPSG:4326) for lat/lon.
3. Maps each LocationID ``L`` to node id ``taxi_{L-1}`` (see above) and
   writes an intermediate CSV, then reuses
   ``scripts/build_knn_graph.py``'s own k-NN adjacency builder (same
   geographic k-NN/distance-cutoff convention as every other hand-built
   graph in this repo) to produce the final graph.npz.

Defaults: ``--k 8 --max-km 6``. The paper describing this dataset
(UrbanGPT) states each region is "approximately 3km x 3km" -- 6km is about
two region-widths, generous enough to catch genuine immediate neighbors
without reaching distant, unrelated zones; k=8 caps how many of those get
kept (an 8-connected-grid-equivalent count), consistent with every other
hand-built KNN graph in this repo.

One zone ends up with NO neighbors within 6km: ``taxi_0`` (LocationID 1 =
Newark Airport, EWR) -- correct, not a bug. EWR is genuinely isolated
(across the river in New Jersey) from every other NYC TLC zone; it's left
disconnected (self-loop only) rather than forced to a fake neighbor.

Usage
-----
    python scripts/build_nyc_taxi_graph.py --out data/nyc_taxi/graph.npz
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_knn_graph import build_knn_adjacency_libpysal, build_knn_adjacency_manual, PysalKNN

TLC_BASE_URL = "https://d37ci6vzurychx.cloudfront.net/misc"
N_VALID_ZONES = 263  # LocationID 1..263; 264/265 are "Unknown"/"N/A" placeholders, not real zones


def _download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"[skip] already downloaded: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)


def _load_zone_centroids(cache_dir: Path) -> pd.DataFrame:
    try:
        import geopandas as gpd
    except ImportError as e:
        raise ImportError(
            "geopandas is required to read the TLC shapefile. Install with: pip install geopandas shapely"
        ) from e

    zones_zip = cache_dir / "taxi_zones.zip"
    lookup_csv = cache_dir / "taxi_zone_lookup.csv"
    _download(f"{TLC_BASE_URL}/taxi_zones.zip", zones_zip)
    _download(f"{TLC_BASE_URL}/taxi_zone_lookup.csv", lookup_csv)

    shp_dir = cache_dir / "taxi_zones"
    if not shp_dir.exists():
        with zipfile.ZipFile(zones_zip) as zf:
            zf.extractall(cache_dir)

    gdf = gpd.read_file(shp_dir / "taxi_zones.shp")  # native CRS: EPSG:2263 (projected, feet)
    if len(gdf) != N_VALID_ZONES:
        raise ValueError(f"expected {N_VALID_ZONES} zones in taxi_zones.shp, got {len(gdf)}")

    # Centroid computed in the native *projected* CRS (safe/undistorted),
    # THEN reproject just the resulting points to lat/lon -- not the other
    # way around (computing centroid() after reprojecting to a geographic
    # CRS first is what triggers shapely/geopandas's own distortion warning).
    centroids_proj = gdf.geometry.centroid
    centroids_latlon = gpd.GeoSeries(centroids_proj, crs=gdf.crs).to_crs(epsg=4326)

    lookup = pd.read_csv(lookup_csv)

    out = pd.DataFrame({
        "LocationID": gdf["LocationID"].astype(int),
        "zone_name": gdf["zone"],
        "borough": gdf["borough"],
        "lat": centroids_latlon.y,
        "lon": centroids_latlon.x,
    }).sort_values("LocationID").reset_index(drop=True)
    out["taxi_id"] = out["LocationID"].apply(lambda i: f"taxi_{int(i) - 1}")

    # Sanity print: cross-reference a few well-known zones.
    print(out[out.LocationID.isin([1, 2, 3, 4, 5])][["taxi_id", "LocationID", "zone_name", "borough", "lat", "lon"]])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache-dir", type=str, default="data/nyc_taxi/_tlc_zone_src",
                    help="where to download/extract the TLC shapefile + lookup CSV")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--max-km", type=float, default=6.0, help="<=0 disables the distance cutoff")
    p.add_argument("--backend", type=str, default="libpysal", choices=["libpysal", "manual"])
    p.add_argument("--out", type=str, default="data/nyc_taxi/graph.npz")
    args = p.parse_args()

    cache_dir = Path(args.cache_dir)
    zones = _load_zone_centroids(cache_dir)

    ids = zones["taxi_id"].tolist()
    coords = zones[["lat", "lon"]].to_numpy(dtype=np.float64)
    max_km = None if args.max_km is not None and args.max_km <= 0 else args.max_km

    backend = args.backend
    if backend == "libpysal" and PysalKNN is None:
        print("[warn] libpysal not installed; falling back to --backend manual")
        backend = "manual"
    build_fn = build_knn_adjacency_libpysal if backend == "libpysal" else build_knn_adjacency_manual
    A = build_fn(ids, coords, k=args.k, max_km=max_km)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, A=A, ids=np.array(ids))

    deg = (A > 0).sum(axis=1) - 1  # exclude self-loop
    isolated = [ids[i] for i in range(len(ids)) if deg[i] == 0]
    print(f"Wrote graph with {len(ids)} nodes, {int((A != 0).sum())} directed edges -> {out_path}")
    print(f"degree (excl. self-loop): min={deg.min()} max={deg.max()} mean={deg.mean():.2f}")
    print(f"isolated nodes (no neighbor within {args.max_km}km): {isolated}")


if __name__ == "__main__":
    main()
