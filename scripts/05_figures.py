"""Figures for round 1 (NRW).

1. hero_border_map.png: night-style parcel map of a border stretch, parcels coloured by size
2. border_profiles.png: binned means against distance to the border, parcels vs fields
3. estimates.png: every pre-registered estimate against its prediction
"""
from pathlib import Path
import glob, json, shutil, zipfile
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
WORK, FIG, RAW = ROOT / "data/work", ROOT / "figures", ROOT / "data/raw"
BG, FG, MUTED = "#0b0f1a", "#e8e6df", "#8a8f9c"
EQ, SH = "#ff9e4a", "#5ec8ff"  # equal division warm, single heir cool
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": FG, "axes.labelcolor": FG,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED})

P = pd.read_parquet(WORK / "parcels.parquet")
F = pd.read_parquet(WORK / "fields.parquet")
R = json.load(open(ROOT / "results/round1_nrw.json"))
muni = gpd.read_file(WORK / "nrw_muni.gpkg")
border = gpd.read_file(WORK / "nrw_border.gpkg")

# ---------- 1. hero map ----------
KREIS = "05382"  # chosen by rule: most farmland parcels within 3 km on both sides
cache = WORK / "hero_parcels.gpkg"
A = P[(P.kreis == KREIS) & (P.iacs_share >= 0.8) & (P.d.abs() <= 3000)]
# window: 14 x 10 km centred on the densest 2 km cell of near-border farmland on both sides
cell = (A.cx // 2000).astype(int).astype(str) + "_" + (A.cy // 2000).astype(int).astype(str)
both = A.groupby(cell).apply(lambda x: min((x.d > 0).sum(), (x.d <= 0).sum()), include_groups=False)
cx, cy = [int(v) * 2000 + 1000 for v in both.idxmax().split("_")]
box = (cx - 7000, cy - 5000, cx + 7000, cy + 5000)
if not cache.exists():
    z = glob.glob(str(RAW / f"alkis/gru_vereinf_{KREIS}000_*.zip"))[0]
    dest = RAW / "alkis/x/hero"
    zipfile.ZipFile(z).extractall(dest)
    g = glob.glob(str(dest / "*.gpkg"))[0]
    fs = gpd.read_file(g, layer="Flurstueck", columns=["flstkennz"], bbox=box)
    fs.to_file(cache, driver="GPKG")
    shutil.rmtree(dest)
fs = gpd.read_file(cache).merge(P[["flstkennz", "iacs_share", "area", "d", "fair_dic"]], on="flstkennz", how="left")
agri = fs[fs.iacs_share >= 0.8]
other = fs[~(fs.iacs_share >= 0.8)]

glow = LinearSegmentedColormap.from_list("glow", ["#3b1d5a", "#a13d6b", "#f07f4f", "#ffd27a", "#fff6d8"])
fig, ax = plt.subplots(figsize=(14, 10.4), facecolor=BG)
ax.set_facecolor(BG)
other.plot(ax=ax, facecolor="#141a29", edgecolor="#1d2436", lw=0.15)
agri.plot(ax=ax, column=np.log10(agri.area), cmap=glow, vmin=2.5, vmax=4.7, edgecolor=BG, lw=0.12)
bx = border.clip(gpd.GeoSeries.from_xy([box[0]], [box[1]]).envelope.union_all().union(
    gpd.GeoSeries.from_xy([box[2]], [box[3]]).envelope.union_all()).envelope, keep_geom_type=True)
for lw, a in ((7, 0.06), (3.5, 0.15), (1.2, 0.9)):
    bx.plot(ax=ax, color="white", lw=lw, alpha=a)
ax.set_xlim(box[0], box[2]); ax.set_ylim(box[1], box[3]); ax.set_axis_off()
mz = muni[muni.intersects(gpd.GeoSeries.from_xy([cx], [cy], crs=muni.crs).buffer(9000).iloc[0])]
for _, m in mz.iterrows():
    p = m.geometry.representative_point()
    if box[0] < p.x < box[2] and box[1] < p.y < box[3]:
        ax.text(p.x, p.y, m.GEN.upper(), color=EQ if m.fair_dic == 1 else SH, fontsize=13, ha="center",
                fontweight="bold", path_effects=[pe.withStroke(linewidth=5, foreground=BG)])
fig.text(0.04, 0.95, "Scars of Inheritance", fontsize=26, fontweight="bold", color=FG)
fig.text(0.04, 0.915, "Farmland parcels in the Rhein-Sieg-Kreis, coloured by size. The white line is the old border between "
         "equal division (orange names) and single heir (blue names).", fontsize=11.5, color=MUTED)
fig.text(0.04, 0.035, f"Across all {R['H1 log parcel area']['n_muni']} border municipalities in North Rhine-Westphalia, parcels change by "
         f"{100*(np.exp(R['H1 log parcel area']['jump'])-1):+.0f}% at the line (95% CI {100*(np.exp(R['H1 log parcel area']['lo'])-1):+.0f}% to "
         f"{100*(np.exp(R['H1 log parcel area']['hi'])-1):+.0f}%): no clean step at the line.", fontsize=12, color=FG)
cax = fig.add_axes([0.80, 0.07, 0.16, 0.012])
sm = plt.cm.ScalarMappable(cmap=glow, norm=plt.Normalize(2.5, 4.7))
cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
cb.set_ticks([3, 4]); cb.set_ticklabels(["0.1 ha", "1 ha"]); cb.outline.set_visible(False)
cax.tick_params(colors=MUTED, labelsize=9)
fig.savefig(FIG / "hero_border_map.png", dpi=170, facecolor=BG)
plt.close(fig)

# ---------- 2. border profiles ----------
def binned(df, y, h=10_000, w=500):
    s = df[df.d.abs() <= h]
    b = (s.d // w) * w + w / 2
    return s.groupby(b)[y].agg(["mean", "count"]).reset_index(names="d")

Ag = P[(P.iacs_share >= 0.8) & (P.area >= 100) & (P.area <= 1e6)].assign(y=lambda t: np.log(t.area))
Fg = F[F.area >= 100].assign(y=lambda t: np.log(t.area))
fig, axs = plt.subplots(1, 2, figsize=(14, 5.6), facecolor=BG, sharey=False)
for ax, df, lab, key in ((axs[0], Ag, "Ownership parcels (cadastre)", "H1 log parcel area"),
                         (axs[1], Fg, "Farmed fields (IACS)", "H3 log field area")):
    ax.set_facecolor(BG)
    b = binned(df, "y")
    for side, col in ((b.d > 0, EQ), (b.d <= 0, SH)):
        ax.scatter(b.d[side] / 1000, np.exp(b["mean"][side]) / 1e4, s=np.sqrt(b["count"][side]) * 1.2, color=col, alpha=0.85, lw=0)
    ax.axvline(0, color="white", lw=1, alpha=0.6)
    r = R[key]
    ax.set_title(f"{lab}\njump at the line {100*(np.exp(r['jump'])-1):+.0f}%  (95% CI {100*(np.exp(r['lo'])-1):+.0f}% to {100*(np.exp(r['hi'])-1):+.0f}%)",
                 color=FG, fontsize=12, loc="left")
    ax.set_xlabel("distance to the inheritance border (km)   single heir  ←  |  →  equal division")
    ax.set_ylabel("geometric mean size (ha)")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "border_profiles.png", dpi=150, facecolor=BG)
plt.close(fig)

# ---------- 3. estimates vs predictions ----------
rows = [("H1 parcel size (log)", "H1 log parcel area", -0.22, "below"),
        ("H2 parcel elongation", "H2 parcel elongation", 0, "above"),
        ("H3 field size (log)", "H3 log field area", None, None),
        ("H4 parcels per ha of field", "H4 agri parcels per ha of field", 0, "above"),
        ("K1 placebo +10 km", "K1 placebo at +10 km (bw 10)", None, None),
        ("K1 placebo -10 km", "K1 placebo at -10 km (bw 10)", None, None),
        ("K1 placebo +15 km", "K1 placebo at +15 km (bw 5)", None, None),
        ("K1 placebo -15 km", "K1 placebo at -15 km (bw 5)", None, None),
        ("K2 H1 with slope", "K2 H1 with slope control", None, None),
        ("K3 H1 away from buildings", "K3 H1 away from buildings (>500 m)", None, None)]
fig, ax = plt.subplots(figsize=(10, 6.2), facecolor=BG); ax.set_facecolor(BG)
for i, (lab, key, thr, how) in enumerate(rows):
    r = R[key]; y = len(rows) - i
    col = FG if lab.startswith("H") else MUTED
    ax.plot([r["lo"], r["hi"]], [y, y], color=col, lw=2.2, alpha=0.9)
    ax.scatter(r["jump"], y, color=col, s=40, zorder=3)
    ax.text(-1.25, y, lab, va="center", ha="left", color=col, fontsize=10.5)
    if thr is not None:
        ax.plot([thr, thr], [y - 0.35, y + 0.35], color=EQ, lw=2)
ax.axvline(0, color="white", lw=0.8, alpha=0.4)
ax.set_xlim(-1.3, 0.6); ax.set_yticks([])
ax.set_xlabel("jump at the border (equal-division side minus single-heir side)")
ax.set_title("Round 1, North Rhine-Westphalia: every pre-registered estimate (orange ticks are the predictions)",
             loc="left", color=FG, fontsize=11.5)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "estimates.png", dpi=150, facecolor=BG); plt.close(fig)
print("figures written; hero window centre", cx, cy)
