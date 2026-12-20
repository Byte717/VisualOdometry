"""The session-2 development gate G, transcribed unchanged from session2/PREREGISTRATION.md, plus the pilots' additional (never replacing) criteria.

Gate G (frozen by the primary session; NOT adjusted here):
 1. >= 70 % of adequately sampled held-out families improve (r_f < 0).
 2. No adequately sampled family with a point-estimated regression > +5 %.
 3. Aggregate improvement >= 10 % (aggregate r <= -0.10) with the cluster-bootstrap 95 % interval excluding 0.
 4. Improvement exceeds the constant calibration (paired aggregate vs constant, CI excludes 0 in favour of the model).
 5. Full-map geometry metrics preserved or improved; invalid-prediction and catastrophic (AbsRel > 1) rates not materially increased (> +1 pp absolute counts as material).
 6. Reproduces across >= 3 seeds (sign and verdict of every seed).
 7. The result holds for ViT-L AND FoundationGeo, not only ViT-B.
Anything not measured is reported as not measured. A gate with any criterion failed is FAIL; underpowered families are listed as unresolved.

`session2_gate` returns 'PASS', 'FAIL' or 'INCOMPLETE' (a criterion not measured or not applicable is never silently counted as met). For a deterministic cue pipeline
criterion 6 has no seeds: it is reported as 'not_applicable_deterministic' and the verdict can then be at best INCOMPLETE until the owner/primary session rules on it.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FamilyResult:
    family: str
    n_groups: int
    rel_change: float           # r_f = AbsRel_model / AbsRel_foundation - 1
    ci_lo: float = float('nan')
    ci_hi: float = float('nan')

    @property
    def adequate(self):
        return self.n_groups >= 20


@dataclass
class GateInputs:
    families: list
    aggregate: float
    aggregate_ci: tuple
    vs_constant_ci: tuple = None      # paired aggregate relative change of model vs constant calibration (lo, hi); negative = model better
    fullmap_ok: object = None         # True / False / None (not measured)
    seeds: object = None              # int number of seeds with the same sign and verdict, or None; 'deterministic' for seedless pipelines
    foundations_ok: object = None     # True if the result holds for ViT-L and FoundationGeo, False if not, None if not measured
    notes: list = field(default_factory=list)


def session2_gate(g: GateInputs):
    adequate = [f for f in g.families if f.adequate]
    unresolved = [f.family for f in g.families if not f.adequate]
    c = {}
    c[1] = (sum(f.rel_change < 0 for f in adequate) / len(adequate) >= 0.70) if adequate else None
    c[2] = (not any(f.rel_change > 0.05 for f in adequate)) if adequate else None
    lo, hi = g.aggregate_ci
    c[3] = bool(g.aggregate <= -0.10 and hi < 0) if hi == hi else None
    c[4] = (g.vs_constant_ci[1] < 0) if g.vs_constant_ci is not None else None
    c[5] = g.fullmap_ok
    if g.seeds == 'deterministic':
        c[6] = 'not_applicable_deterministic'
    else:
        c[6] = (g.seeds >= 3) if g.seeds is not None else None
    c[7] = g.foundations_ok
    failed = [k for k, v in c.items() if v is False]
    unknown = [k for k, v in c.items() if v is None or v == 'not_applicable_deterministic']
    verdict = 'FAIL' if failed else ('INCOMPLETE' if unknown else 'PASS')
    return {'criteria': c, 'failed': failed, 'not_measured_or_not_applicable': unknown, 'unresolved_families': unresolved, 'verdict': verdict}


# ---------------------------------------------------------------- pilot-specific criteria (in addition to gate G). Thresholds are frozen in thresholds.json.
def pilot_pa(h):
    """HA1..HA4 from a dict of measured quantities; missing -> None."""
    def chk(k, f):
        return None if h.get(k) is None else bool(f(h[k]))
    return {
        'HA1_independence': chk('n_fam_corr_le_0p5', lambda n: n >= 4) if h.get('bias_spread_le_0p05') in (True, None) else False,
        'HA2_accuracy': chk('n_fam_consensus_rmse_le_0p8_best', lambda n: n >= 4),
        'HA3_payoff': None if h.get('agg_rel') is None else bool(h['agg_rel'] <= -0.03 and h['agg_hi'] < 0 and h['frac_improved'] >= 0.6 and h['worst_family'] <= 0.03),
        'HA4_gravity': chk('gravity_ok_frac', lambda f: f >= 0.85),
    }


def pilot_pb(h):
    def chk(k, f):
        return None if h.get(k) is None else bool(f(h[k]))
    return {
        'HB1_dimensions_external': chk('n_external_pass', lambda n: n >= 2),
        'HB1_dimensions_measured_only': chk('n_measured_only_pass', lambda n: n >= 6),
        'HB2_availability': None if h.get('avail_ge1') is None else bool(h['avail_ge1'] >= 0.5 and h.get('avail_ge2cat', 0) >= 0.25),
        'HB3_information': None if h.get('n_fam_partial_ok') is None else bool(h['n_fam_partial_ok'] >= 3 and h.get('tau_tot_ok', False)),
        'HB4_transfer': None if h.get('agg_vs_foundation') is None else bool(h['agg_vs_foundation'] <= -0.05 and h['agg_vs_best_control'] <= -0.03 and h['agg_hi'] < 0
                                                                              and h['frac_improved'] >= 0.6 and h['worst_family'] <= 0.03),
        'HB5_not_recognition': chk('recognition_flag', lambda f: not f),
        'stop_tau_g': None if h.get('tau_g') is None else bool(h['tau_g'] <= 0.18),
    }


def pilot_pc(h):
    def chk(k, f):
        return None if h.get(k) is None else bool(f(h[k]))
    return {
        'HC1_error_structure': None if h.get('kappa') is None else bool(h['kappa'] <= 0.4 and h['sd_ratio'] <= 2.0),
        'HC2_information': chk('n_fam_partial_ok', lambda n: n >= 3),
        'HC3_transfer': None if h.get('agg_rel') is None else bool(h['agg_rel'] <= -0.03 and h['agg_hi'] < 0 and h['frac_improved'] >= 0.6 and h['worst_family'] <= 0.03),
    }
