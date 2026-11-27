"""Round 2 (Hesse): fetch cadastre parcels and land use tile by tile from the free
HVBG "WFS HE ALKIS Vereinfacht" service and reduce each tile to a small table.

Deviations from round 1, forced by data access (see README):
- Hesse IACS fields are not reachable (inspire-geo.ibykus.net times out), so a parcel
  counts as agricultural when at least 80 % of it is ALKIS land use "Landwirtschaft".
- K3 uses distance to the nearest settlement land-use polygon instead of to buildings.

Each parcel is kept only in the 2 km tile that holds its centroid, so tiles do not overlap.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import io, os, time, tempfile
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
import requests

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data/work"
TILES = WORK / "hes_tiles"; TILES.mkdir(parents=True, exist_ok=True)
URL = "https://www.gds.hessen.de/wfs2/aaa-suite/cgi-bin/alkis/vereinf/wfs"
SETTLE = {"Wohnbaufläche", "Industrie- und Gewerbefläche", "Fläche gemischter Nutzung",
          "Fläche besonderer funktionaler Prägung", "Sport-, Freizeit- und Erholungsfläche"}
T, PAD = 2000, 600

muni = gpd.read_file(WORK / "hes_muni.gpkg")
border = gpd.read_file(WORK / "hes_border.gpkg").geometry.iloc[0]
band = muni[~muni.is_city & muni.fair_dic.notna()].union_all().intersection(border.buffer(20_000))
shapely.prepare(band)
x0, y0, x1, y1 = band.bounds
tiles = [(x, y) for x in np.arange(x0 // T * T, x1, T) for y in np.arange(y0 // T * T, y1, T)
         if band.intersects(shapely.box(x, y, x + T, y + T))]
print("tiles:", len(tiles), flush=True)


def get(typename, box):
    params = dict(SERVICE="WFS", VERSION="2.0.0", REQUEST="GetFeature", TYPENAMES=typename,
                  SRSNAME="urn:ogc:def:crs:EPSG::25832",
                  BBOX=",".join(str(int(v)) for v in box) + ",urn:ogc:def:crs:EPSG::25832")
    for attempt in range(5):
        try:
            r = requests.get(URL, params=params, timeout=180)
            if r.status_code == 200 and b"FeatureCollection" in r.content[:2000]:
                break
        except requests.RequestException:
            pass
        time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"failed {typename} {box}")
    if b"<wfs:member" not in r.content:
        return gpd.GeoDataFrame(geometry=[], crs=25832)
    fd, path = tempfile.mkstemp(suffix=".gml", dir=TILES); os.close(fd)
    try:
        open(path, "wb").write(r.content)
        g = gpd.read_file(path)
    finally:
        os.remove(path)
        if os.path.exists(path[:-4] + ".gfs"): os.remove(path[:-4] + ".gfs")
    return g.set_crs(25832, allow_override=True)


def elongation(geoms):
    out = []
    for r in shapely.oriented_envelope(geoms):
        c = shapely.get_coordinates(r)
        if len(c) < 4: out.append(np.nan); continue
        a = np.hypot(*(c[1] - c[0])); b = np.hypot(*(c[2] - c[1]))
        out.append(max(a, b) / max(min(a, b), 1e-6))
    return np.array(out)


def do_tile(xy):
    x, y = xy
    out = TILES / f"{int(x)}_{int(y)}.parquet"
    if out.exists():
        return 0
    fs = get("ave:Flurstueck", (x, y, x + T, y + T))
    if len(fs) == 0:
        pd.DataFrame().to_parquet(out); return 0
    fs = fs[fs.geometry.notna() & fs.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    cen = fs.geometry.centroid
    inside = (cen.x >= x) & (cen.x < x + T) & (cen.y >= y) & (cen.y < y + T)
    fs, cen = fs[inside].copy(), cen[inside]
    nu = get("ave:Nutzung", (x - PAD, y - PAD, x + T + PAD, y + T + PAD))
    agri = nu[nu.nutzart == "Landwirtschaft"].geometry.values if len(nu) else np.array([])
    settle = nu[nu.nutzart.isin(SETTLE)].geometry.values if len(nu) else np.array([])
    geoms = fs.geometry.values
    share = np.zeros(len(fs))
    if len(agri):
        tr = shapely.STRtree(agri)
        pi, ai = tr.query(geoms, predicate="intersects")
        inter = shapely.area(shapely.intersection(geoms[pi], agri[ai]))
        share = np.bincount(pi, weights=inter, minlength=len(fs)) / shapely.area(geoms)
    sd = np.full(len(fs), float(PAD))
    if len(settle):
        tr = shapely.STRtree(settle)
        idx, dist = tr.query_nearest(cen.values, return_distance=True, all_matches=False)
        sd[idx[0]] = np.minimum(dist, PAD)
    df = pd.DataFrame(dict(flstkennz=fs.flstkennz.values, gmdschl=fs.gmdschl.astype(str).values,
                           area=shapely.area(geoms), elong=elongation(geoms), agri_share=np.clip(share, 0, 1),
                           settle_dist=sd, cx=cen.x.values, cy=cen.y.values))
    df.to_parquet(out)
    return len(df)


t0, n, done = time.time(), 0, 0
with ThreadPoolExecutor(4) as ex:
    futs = {ex.submit(do_tile, t): t for t in tiles}
    for f in as_completed(futs):
        try:
            n += f.result()
        except Exception as e:
            print("tile failed", futs[f], e, flush=True)
        done += 1
        if done % 200 == 0:
            print(f"{done}/{len(tiles)} tiles, {n:,} new parcels, {time.time()-t0:.0f}s", flush=True)
print("finished", done, "tiles", n, "parcels")
