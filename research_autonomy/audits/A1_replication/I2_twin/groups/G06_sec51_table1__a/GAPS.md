# Gaps

- No row value is missing from the saved scripts (recompute_g06a.py, check_choice_places.py, build_recomputed.py).
- Format step added: point, lo, hi, lo_sd and hi_sd of all rows are rounded to five decimals, as in the returned A1 rows (the saved script wrote full precision; no saved script holds this rounding). Alternatives and lo_alts/hi_alts are not rounded.
