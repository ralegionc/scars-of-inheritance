# Scars of Inheritance

![Farmland parcels at the old inheritance border near Langen and Dreieich, Hesse](figures/hero_border_map_hesse.png)

For centuries, parts of western Germany split a farmer's land equally among all children (Realteilung). Other parts handed the farm whole to one heir (Anerbenrecht). Equal division should chop land into ever smaller strips. This project asks whether that border can still be seen in today's land registry, two centuries later and after decades of state land consolidation (Flurbereinigung).

The tests were pre-registered before any parcel data was opened ([PREREGISTRATION.md](PREREGISTRATION.md)), run in North Rhine-Westphalia (round 1), then repeated in Hesse (round 2) with the same estimator.

## Short answer

**Equal-division country has smaller fields, but there is no sharp step at the old border.**

- Across the wider band, farmland parcels on the equal-division side are much smaller: 17 % smaller within 10 km of the line in North Rhine-Westphalia, and 38 % smaller in Hesse.
- At the line itself, the change is small and not significant: -8 % in North Rhine-Westphalia, -7 % in Hesse.
- Pooled over both states, the jump is **-7 % (95 % CI -16 % to +2 %)**. That rules out the step of at least 20 % that I pre-registered.
- Parcel size falls smoothly across the line. It slopes rather than steps.

![Binned parcel size against distance to the border, both states](figures/border_profiles_both.png)

## Results

| Test | Prediction | North Rhine-Westphalia | Hesse |
|---|---|---|---|
| H1 parcel size jump (log) | below -0.22 | -0.082 [-0.241, +0.078] failed | -0.072 [-0.189, +0.044] failed |
| H2 parcels more elongated | positive | -0.34 [-0.86, +0.17] failed | +0.25 [-0.36, +0.86] failed |
| H3 farmed fields forget the border | field jump under half the parcel jump | +0.014 [-0.066, +0.082] failed | not testable (no field data) |
| H4 more parcels per ha of field | positive | +0.10 [-0.13, +0.34] failed | not testable |
| K1 placebo borders as big as half of H1 | at most 1 of 4 | 2 of 4 (fails) | 0 of 4 (passes) |
| K2 H1 with slope control | keeps over half | -0.091 (keeps all) | -0.068 (keeps 94 %) |
| K3 H1 far from settlement | sign holds | -0.034, sign holds | -0.047, sign holds |
| Planted -0.357 shrink recovered as | -0.439 / -0.429 expected | -0.439 | -0.429 |

The planted-effect rows are the pipeline check. I added a fake 30 % shrink on the equal-division side, and the estimator recovered it exactly in both states, along with a fake 10 % shrink. So the tests had the power to see the predicted effect; the null is a finding, not a bug.

![Every pre-registered estimate, both rounds](figures/estimates_both.png)

## What the slope means

There are two readings, and these data cannot separate them:

1. **The border is blurred.** Inheritance is coded per modern municipality, and most were merged in the 1970s. A merged municipality is coded by its historical majority, so villages near the line can sit on the "wrong" side. That turns a real step into a slope.
2. **There never was a border effect.** Inheritance custom followed the land (river valleys, wine and fruit areas, early settlement and population density), and parcel size follows the same land smoothly.

Hesse fits reading 2 slightly better. Its placebo borders are clean, its gradient is steep and steady across 20 km, and the land-use mask lets settlement-fringe parcels in. The decisive test would code inheritance by Gemarkung (the old village territories) from the 1950s survey maps, so the line is no longer smeared across merged municipalities.

![Round 1 map, Rhein-Sieg-Kreis](figures/hero_border_map.png)

## Data

- **Inheritance coding:** Hager & Hilbig (2019), "Do Inheritance Customs Affect Political and Social Inequality?", AJPS. [Replication data, Harvard Dataverse](https://doi.org/10.7910/DVN/ZUH3UG). `fair_dic` = 1 if most of the municipality historically divided land equally.
- **NRW parcels:** Geobasis NRW, ALKIS "Grundrissdaten vereinfacht" GeoPackages, 16 border counties, 3.4 million parcels (dl-de/zero-2-0).
- **NRW farmed fields:** Landwirtschaftskammer NRW, IACS Teilschläge (LWK-TSCHLAG).
- **Hesse parcels and land use:** HVBG "WFS HE ALKIS Vereinfacht" (free under § 24 HVGG), 4,332 tiles of 2 km, 3.4 million parcels within 20 km of the border.
- **Boundaries:** BKG VG250. **Terrain:** Copernicus GLO-30 DEM.

## Method

- Local linear regression on signed distance to the border (positive on the equal-division side), with a separate slope on each side.
- Triangular kernel, 10 km bandwidth (5 and 20 km as robustness).
- Controls: municipal elevation and border-segment fixed effects.
- Standard errors clustered by municipality, because inheritance is assigned per municipality.
- Both rounds use the same code (`scripts/rdlib.py`).

## Deviations from the pre-registration

- **K1, both rounds:** the parcel data reach 20 km, so the placebo borders sit at ±10 km (10 km band) and ±15 km (5 km band) instead of ±10 and ±20 km.
- **K2, both rounds:** slope is read at each parcel's centroid from a smoothed 30 m grid, not averaged over the parcel.
- **Hesse, written down before any Hesse analysis:** the Hesse IACS server (inspire-geo.ibykus.net) did not answer. So:
  - "Agricultural" means at least 80 % ALKIS land use "Landwirtschaft".
  - H3 and H4 could not be tested.
  - K3 uses distance to settlement land use instead of distance to buildings.
  - Oberzent, Wesertal and Hanau are missing from the coding and are dropped.

## Reproduce

```
python scripts/01_border.py 05        # NRW municipalities and border
python scripts/02_parcels.py          # NRW parcels and fields (needs the downloads below)
python scripts/03_slope.py            # NRW terrain slope
python scripts/04_rd.py               # round 1 -> results/round1_nrw.json
python scripts/05_figures.py          # round 1 figures
python scripts/01_border.py 06        # Hesse municipalities and border
python scripts/02h_hesse_fetch.py     # Hesse tiles from the WFS (about 75 min)
python scripts/06_hesse.py            # round 2 -> results/round2_hesse.json
python scripts/07_figures_round2.py   # round 2 figures
```

Put these in `data/raw`:

- the Hager & Hilbig `Data_Main` file
- VG250 (GeoPackage)
- the NRW cadastre county zips from `opengeodata.nrw.de/produkte/geobasis/lk/akt/gru_vereinfacht_gpkg/`
- LWK-TSCHLAG
- the Copernicus DEM tiles N49 to N51, E005 to E010

The NRW cadastre needs about 3.5 GB for the zips, plus room to unpack one county at a time.
