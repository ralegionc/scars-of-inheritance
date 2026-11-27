# Scars of Inheritance: pre-registration

Written 2026-11-27, before any parcel data was downloaded or opened.

## Question

Parts of western Germany split farmland equally among all heirs (Realteilung). Other parts passed the farm whole to one heir (Anerbenrecht). Does that border still show in the shape of land today? And has land consolidation (Flurbereinigung) plus leasing erased it from the fields people farm, while leaving it in who owns what?

## Data

- **Inheritance coding:** Hager & Hilbig (2019, AJPS) replication data, `fair_dic` = 1 if most of the municipality historically divided land equally. Municipality level, 8,670 West German municipalities.
- **Ownership parcels:** ALKIS Flurstücke from Geobasis NRW, "Grundrissdaten vereinfacht" (open data, dl-de/zero-2-0).
- **Farmed fields:** NRW Chamber of Agriculture IACS Teilschläge (LWK-TSCHLAG), the field parts farmers declare for subsidies.
- **Municipal boundaries:** BKG VG250.

## Round 1 region

North Rhine-Westphalia only. The border runs inside one state (Eifel, Rhineland, Bergisches Land, Siegerland against Westphalia and the lower Rhine), so state law, state cadastre practice and state subsidy rules are the same on both sides.

## Units and sample

- An **agricultural parcel** is an ALKIS Flurstück whose area is at least 80 % covered by IACS fields. Parcels under 100 m² or over 100 ha are dropped as artefacts.
- A **field** is one IACS Teilschlag polygon.
- Signed distance d to the inheritance border: positive on the equal-division side. Main bandwidth 10 km, robustness 5 and 20 km.
- Municipalities that are cities (kreisfreie Städte) are excluded.

## Outcomes

1. log parcel area
2. parcel elongation: long side / short side of the minimum rotated rectangle
3. log field area
4. parcels per field: number of agricultural parcels whose centroid falls inside a field, per hectare of field

## Hypotheses

- **H1 (ownership scar):** Agricultural parcels are smaller on the equal-division side at the border. Prediction: jump in log area below -0.22 (parcels at least 20 % smaller), 95 % CI excluding 0.
- **H2 (strips):** Parcels are more elongated on the equal-division side. Prediction: positive jump in elongation, CI excluding 0.
- **H3 (farming forgets):** The jump in log field area is less than half the jump in log parcel area (in absolute value). Tested with a bootstrap over municipalities for the difference.
- **H4 (patchwork under the field):** More parcels per hectare of field on the equal-division side. Prediction: positive jump, CI excluding 0.

## Method

- Local linear regression in d with separate slopes on each side, triangular kernel, bandwidth as above.
- Controls: municipality mean elevation (from Hager & Hilbig) and border-segment fixed effects (nearest county pair).
- Inference: standard errors clustered by municipality, since the treatment is assigned by municipality. Parcel-level n is large, the effective n is the number of municipalities.

## Checks that can fail

- **K1 placebo borders:** move the border 10 km and 20 km into each side (iso-distance lines) and re-estimate. If more than 1 of the 4 placebo jumps in log parcel area is as large as half the real one, H1 is declared unreliable.
- **K2 terrain:** add mean slope per parcel from a DEM. If the H1 jump shrinks by more than half, the scar is called terrain, not inheritance.
- **K3 urban leakage:** re-run H1 dropping parcels within 500 m of buildings. The sign must hold.

## Known caveats written in advance

- Municipal coding is coarse: merged post-1975 municipalities are coded by their historical majority, so the border is blurred. That biases towards no jump.
- Equal-division areas are hillier and poorer. That is why K2 exists.
- The historical inheritance maps may themselves have been drawn partly from observed fragmentation. If so, H1 is partly circular. H3 and H4 are not affected by that.

## Round 2 (planned)

Replicate in Hesse, where the border runs through many counties, with the same rules and no changes after seeing round 1 except fixing bugs.

### Round 2 addendum (2026-11-27, written after round 1 results, before any Hesse parcel was analysed)

Data access forced three changes. Nothing else changes: same estimator, bandwidths, thresholds and checks.

- **Agricultural parcels:** Hesse's IACS service (inspire-geo.ibykus.net) does not answer, so a parcel is agricultural when at least 80 % of it is ALKIS actual land use "Landwirtschaft". Parcels come from the free HVBG "WFS HE ALKIS Vereinfacht".
- **H3 and H4 cannot be tested** in Hesse, because they need farmed fields.
- **K3:** distance to the nearest settlement land-use polygon (residential, industrial, mixed, special-function, recreation) replaces distance to buildings.
- **K1:** the same ±10 km and ±15 km placebo positions as in round 1.
- Three municipalities created by mergers after 2014 (Oberzent, Wesertal) and Hanau are not in the Hager & Hilbig coding and are dropped.

Round 2 succeeds for H1 only if the jump in log parcel area is below -0.22 with a 95 % CI excluding 0, as in round 1.
