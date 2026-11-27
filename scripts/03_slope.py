"""Add terrain slope (degrees, Copernicus GLO-30) at parcel and field centroids, for check K2.

Deviation from the pre-registration: slope is read at the centroid from a 3x3-smoothed
slope grid, not averaged over the whole parcel. Most parcels are smaller than 90 x 90 m,
so the two are close.
"""
from pathlib import Path
import glob
import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge
from scipy.ndimage import uniform_filter
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data/work"

srcs = [rasterio.open(f) for f in sorted(glob.glob(str(ROOT / "data/raw/dem/*.tif")))]
dem, tr = merge(srcs)
dem = dem[0].astype("float64")
rows = np.arange(dem.shape[0])
lat = tr.f + tr.e * (rows + 0.5)
dy = abs(tr.e) * 111_320.0
dx = tr.a * 111_320.0 * np.cos(np.radians(lat))[:, None]
gy, gx = np.gradient(dem)
slope = np.degrees(np.arctan(np.hypot(gx / dx, gy / dy)))
slope = uniform_filter(slope, 3)

to_ll = Transformer.from_crs(25832, 4326, always_xy=True)


def sample(df):
    lon, la = to_ll.transform(df.cx.values, df.cy.values)
    c = ((lon - tr.c) / tr.a).astype(int)
    r = ((la - tr.f) / tr.e).astype(int)
    ok = (r >= 0) & (r < slope.shape[0]) & (c >= 0) & (c < slope.shape[1])
    out = np.full(len(df), np.nan)
    out[ok] = slope[r[ok], c[ok]]
    return out


for name in ("parcels", "fields"):
    df = pd.read_parquet(WORK / f"{name}.parquet")
    df["slope"] = sample(df)
    df.to_parquet(WORK / f"{name}.parquet")
    print(name, "slope median", round(float(np.nanmedian(df.slope)), 2), "missing", int(df.slope.isna().sum()))
