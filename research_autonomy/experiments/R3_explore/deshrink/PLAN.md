# Deshrink: frozen plan, written before any judge-half score

Code is frozen: `table.py`, `test.py`, `run.py`. Parameters are fitted on the dev half of the other families only and applied to the judge half of the held-out family.

## Data
- Families (9, equal weight): pack ETH3D (indoor and outdoor together), ARKit video, Argoverse 2; public NYUv2, KITTI, iBims-1, DDAD, DIODE, HAMMER. Public ETH3D is not used (same scenes as the pack).
- Base on pack rows is the per-pixel ensemble. Base on public rows is the mean of the four members' published e. Corrections are added to ln depth.
- Member size on public rows: MoGe-2 record `lpm` + (e_member - e_MoGe2).
- LAD fits (matching mean |e|), equal weight per family, then per scene. Clipped methods: grid over (k, mu0), then Nelder-Mead.

## Change forced after the first dev run
On pack rows the first run took member medians over the whole map. Sky is included there and members disagree about it: AV2 variance was .210 whole-map and .002 at truth pixels. That is not the quantity built for public rows. Pack p, v (and u for driver-16) are now medians over the truth pixel LOCATIONS (no truth values). A deployed version would need a sky mask. The first run is kept (`dev_fullmap.log`): there em2 and contrarian-1 were -5.0%.
weak-supervision-3 keeps the whole-map ensemble median, as its text says.

## Methods
| Idea | Frozen method | Controls |
|---|---|---|
| error-model-2 | delta = clip(k v (p - mu0), .15) | constant; stretch c(p - mu0); v permuted within family; refit without HAMMER |
| contrarian-1 | the same, clip .4 | constant, stretch (shared with above); v permuted; refit without HAMMER; score without empty tables (`naked`, 371 images) |
| driver-16 | delta = c0 + c1 u, fitted per scene type (indoor, outdoor; the type label is taken as known, which favours the idea) | constant per type |
| weak-supervision-3 | ln Z - a w softplus((u0 - u)/w); leave one of ARKit, ETH3D (both types), AV2 out; scenes weighted equally | constant; linear in u |

Slopes (computed once on judge): error-model-2 step 1 = OLS of true ln median depth on p, within family and pooled with family intercepts. driver-16 = OLS of (u - e) on u within scene type, no family intercepts (with intercepts as sensitivity). Scene bootstrap.

## Kill rules (from the idea texts, unchanged)
- error-model-2: step 1: slope <= 1.00 in two of three families, or pooled interval includes 1. Step 3: macro gain < 5%, or interval includes 0, or any family worse by more than max(.005, 5%).
- contrarian-1: gain < 4% or interval includes 0; k not positive in every fold; a control reaches half the gain; gain without HAMMER < 1.5%; any family > 3% worse.
- driver-16: slope interval includes 1, or gain < 3%.
- weak-supervision-3: gain < 10% on ARKit or ETH3D indoor, or ARKit interval includes 0; ETH3D outdoor or AV2 > 3% worse; gain over the better control < 3% (macro of the four); fitted onset differs by more than 2x between the ETH3D+AV2 and ARKit+AV2 fits.

## Already known from dev
- error-model-2 and contrarian-1 and driver-16 fail on dev. They are scored on judge only for the record.
- weak-supervision-3 already fails on the onset rule (16.3 m against 0.37 m), which is fixed by the dev fits. Its judge score cannot rescue it.
- The focus-distance mimic is secondary and stays on dev.
