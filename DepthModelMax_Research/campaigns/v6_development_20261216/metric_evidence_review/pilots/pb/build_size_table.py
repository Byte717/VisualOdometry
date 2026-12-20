"""Builds the FROZEN physical-size table (pb/size_table.json + pb/size_table.sha256) from sources recorded below. Deterministic; run once, then the JSON is frozen.

Principles
  * An entry is ACTIVE in the external-prior variants only if both its nominal size and the way it varies are backed by a recorded source. Derived numbers
    (mixture median, log-sd) are COMPUTED here from the published inputs, never typed in.
  * Where a source gives only a nominal value or a bound (doors, furniture, vehicles), the entry is marked `variability: measured_required`: its spread must be MEASURED on
    training families (pb/variability.py) and then belongs to the dataset-fitted variant, not to the physical prior.
  * Entries without a verified source are listed as `excluded_no_verified_source` (detected and measured for the audit, never used as a physical prior).
Sources were read on 2026-12-17 (Wikipedia pages as secondary transcriptions of the standards; the primary documents are named).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent

NHANES = {'men': {'p05': 162.8, 'p10': 165.8, 'p15': 167.6, 'p25': 170.1, 'p50': 175.4, 'p75': 180.2, 'p85': 182.9, 'p90': 184.7, 'p95': 187.4},
          'women': {'p05': 149.8, 'p10': 152.5, 'p15': 153.9, 'p25': 156.4, 'p50': 161.3, 'p75': 166.0, 'p85': 168.4, 'p90': 170.2, 'p95': 172.5}}


def person_entry():
    """50:50 sex mixture of normal approximations to the published adult stature distributions (mean = p50, sd = (p95 - p05) / 3.29)."""
    comps = []
    for sex in ('men', 'women'):
        p = NHANES[sex]
        comps.append((p['p50'] / 100.0, (p['p95'] - p['p05']) / 100.0 / 3.2897))
    x = np.linspace(1.2, 2.2, 20001)
    pdf = sum(0.5 * np.exp(-0.5 * ((x - m) / s) ** 2) / (s * math.sqrt(2 * math.pi)) for m, s in comps)
    cdf = np.cumsum(pdf)
    cdf /= cdf[-1]
    median = float(np.interp(0.5, cdf, x))
    lx = np.log(x)
    mean_l = float((pdf * lx).sum() / pdf.sum())
    sd_l = float(math.sqrt((pdf * (lx - mean_l) ** 2).sum() / pdf.sum()))
    return {
        'id': 'person_adult_standing_height', 'category': 'person', 'dimension': 'height', 'orientation': 'vertical',
        'applicability': 'upright STANDING adults only (reject sitting, bending, children, crowds, partial bodies); pose and footwear are not in the published variability',
        'nominal_m': median, 'log_sd_published': sd_l, 'modes_m': None,
        'variability': 'published_percentiles_derived_mixture',
        'derivation': 'normal approximation per sex (mean = p50, sd = (p95-p05)/3.29), 50:50 sex mixture; numbers computed in build_size_table.person_entry()',
        'source': {'citation': 'Fryar CD, Carroll MD, Gu Q, Afful J, Ogden CL. Anthropometric reference data for children and adults: United States, 2015-2018. NCHS, Vital Health Stat 3(46), 2021, Tables 9 and 11 (adults 20+, all groups)',
                   'inputs_cm': NHANES, 'quality': 'primary tables transcribed by secondary web pages that quote the NCHS percentiles; the PDF itself was not retrievable (HTTP 403)'},
        'caveats': ['US civilian non-institutionalised adults only; other populations differ by several cm', 'sex ratio 50:50 is an assumption', 'standing height only',
                    'children and sitting people are an atypical component that must be handled by the outlier model, not by this entry'],
        'status': 'external_nominal_and_variability_frozen'}


def table():
    e = [person_entry()]
    e.append({'id': 'paper_sheet_long_edge', 'category': 'paper sheet', 'dimension': 'long edge', 'orientation': 'planar',
              'applicability': 'a flat, fully visible sheet; extent measured in the sheet plane; rejected if the plane normal is not within 30 deg of the viewing ray (foreshortening)',
              'nominal_m': None, 'log_sd_published': 0.0017, 'modes_m': [0.2794, 0.297], 'mode_weights': 'unknown_region_dependent (equal weights assumed, flagged)',
              'variability': 'standardised_two_modes',
              'derivation': 'US Letter 8.5 x 11 in = 215.9 x 279.4 mm; ISO 216 A4 = 210 x 297 mm (A-series: aspect sqrt 2, A0 = 1 m^2, rounded to mm); log_sd_published is the mm rounding only',
              'source': {'citation': 'ANSI/ASME Y14.1 (Letter) and ISO 216:2007 (A4); numbers confirmed on Wikipedia "Paper size" (Letter 8.5 in x 11 in; 216 mm x 279 mm) and "ISO 216" (A-series definition)',
                         'quality': 'standards are paywalled; secondary transcription'},
              'caveats': ['sheets are rarely resolved to >= 30 px in the datasets; documents may be cut, folded or other sizes (Legal, A5)'],
              'status': 'external_nominal_and_variability_frozen'})
    e.append({'id': 'door_height_us_customary', 'category': 'door', 'dimension': 'height', 'orientation': 'vertical',
              'applicability': 'door leaf or frame opening standing on the floor, fully visible vertically; leaf height, not frame+transom',
              'nominal_m': 2.032, 'log_sd_published': None, 'modes_m': [1.9812, 2.032],
              'mode_weights': 'unknown (most residential passage doors are 80 in)',
              'variability': 'measured_required',
              'derivation': '78 in = 1.9812 m; 80 in = 2.032 m',
              'source': {'citation': 'Wikipedia "Door" (standard US door sizes: customary heights 78 or 80 in; most residential passage doors 30 in x 80 in), itself citing a mill-work catalogue',
                         'quality': 'secondary; says nothing about the share of 84/96 in doors, commercial doors, or non-US doors'},
              'caveats': ['the published modes are an INCOMPLETE description of the population; the real spread (including other regions and 84/96 in doors) must be measured on training families'],
              'status': 'external_nominal_variability_must_be_measured'})
    pending = [('chair_total_height', 'chair', 'height'), ('table_desk_height', 'table/desk', 'height'), ('kitchen_counter_height', 'counter', 'height'),
               ('refrigerator_height', 'refrigerator', 'height'), ('bed_length', 'bed', 'length'), ('monitor_tv_width', 'monitor/tv', 'width'), ('car_width', 'car', 'width'),
               ('car_height', 'car', 'height'), ('bus_height', 'bus', 'height'), ('stop_sign_width', 'stop sign', 'width')]
    for i, c, d in pending:
        e.append({'id': i, 'category': c, 'dimension': d, 'orientation': 'vertical' if d == 'height' else 'horizontal', 'applicability': 'to be defined with the source',
                  'nominal_m': None, 'log_sd_published': None, 'modes_m': None, 'variability': 'measured_required',
                  'source': None, 'caveats': ['no verified source obtained for this review; estimating a nominal value from memory is not permitted'], 'status': 'excluded_no_verified_source'})
    return {'version': 'size_table_v1_2026-12-17', 'frozen': True, 'units': 'metres; log_sd in natural-log units',
            'prior_variants': {'P-phys': 'entries with status external_nominal_and_variability_frozen only',
                               'P-phys+meas': 'external nominal/modes + variability measured on TRAINING families (dataset-fitted spread; centres stay external)',
                               'P-emp': 'centres and spreads measured on TRAINING families (fully dataset-fitted)'},
            'entries': e}


def canonical(t):
    return json.dumps(t, sort_keys=True, separators=(',', ':'))


def main(argc, *argv):
    t = table()
    (OUT / 'size_table.json').write_text(json.dumps(t, indent=1, sort_keys=False))
    sha = hashlib.sha256(canonical(json.loads((OUT / 'size_table.json').read_text())).encode()).hexdigest()
    (OUT / 'size_table.sha256').write_text(sha + '\n')
    p = t['entries'][0]
    print('person nominal', round(p['nominal_m'], 4), 'log_sd', round(p['log_sd_published'], 4), 'sha256', sha)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
