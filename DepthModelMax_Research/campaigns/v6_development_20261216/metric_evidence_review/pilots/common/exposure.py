"""Exposure bookkeeping: what a model's PUBLISHED training tables list, versus what the V6 heads were trained on.

Three separate facts are never merged:
  (1) documented pretraining exposure of a third-party model  -> status strings below (from papers; absence in a published table is NOT proof of no exposure);
  (2) V6 head training exposure  -> `v6_head_status` (which families a given V6 head or LOFO fold was fitted on);
  (3) the pilot's own fitted parameters (priors, biases)  -> recorded per run in the output records, never here.
No status string claims a dataset is 'unseen', 'clean', 'unexposed' or 'zero-shot'; `check_vocabulary` enforces that.
"""
from __future__ import annotations

DOC = 'documented_in_published_training_table'
NOT_LISTED = 'not_listed_in_published_table_not_proof_of_absence'
EVAL_ONLY = 'listed_as_evaluation_benchmark_in_paper'
QUAL = 'appears_only_in_qualitative_figure'
UNVERIFIED = 'status_not_verified'
NOT_AUDITED = 'recognition_model_without_metric_labels_not_audited'

# source -> dataset key -> (status, evidence)
EXPOSURE = {
    'moge2': {
        'av2': (DOC, 'arXiv 2507.02546 training table: Argoverse2, 7.1 % weight, LiDAR, metric scale'),
        'arkitscenes': (DOC, 'arXiv 2507.02546 training table: ARKitScenes, 8.3 % weight, listed as SfM, metric scale'),
        'sunrgbd': (NOT_LISTED, 'not in the 24-dataset list (text scan)'),
        'tum': (NOT_LISTED, 'not in the 24-dataset list (text scan)'),
    },
    'foundationgeo': {
        'av2': (DOC, 'arXiv 2607.11588 Table 1: Argoverse2, 1.5 M frames'),
        'arkitscenes': (DOC, 'arXiv 2607.11588 Table 1: ARKitScenes, 441 K frames'),
        'sunrgbd': (NOT_LISTED, 'not in Table 1 (text scan)'),
        'tum': (NOT_LISTED, 'not in Table 1 (text scan)'),
    },
    'unidepthv2': {
        'av2': (DOC, 'arXiv 2502.20110 training list (23 datasets): Argoverse2'),
        'arkitscenes': (DOC, 'arXiv 2502.20110 training list: ARKit-Scenes'),
        'sunrgbd': (EVAL_ONLY, 'arXiv 2502.20110 Table 1 benchmark'),
        'tum': (QUAL, 'arXiv 2502.20110 qualitative figure; not in the training list'),
    },
    'da3_metric': {
        'av2': (DOC, 'arXiv 2511.10647: metric model trained on 14 datasets incl. Argoverse'),
        'arkitscenes': (DOC, 'arXiv 2511.10647: ARKitScenes (4,388 scenes) and metric-model list'),
        'sunrgbd': (EVAL_ONLY, 'arXiv 2511.10647 metric benchmark'),
        'tum': (NOT_LISTED, 'text scan'),
    },
    'mapanything': {d: (NOT_LISTED, 'keyword scan of arXiv 2509.13414 HTML only; not an exhaustive audit') for d in ('av2', 'sunrgbd', 'arkitscenes', 'tum')},
    'geocalib': {d: (NOT_LISTED, 'trained on OpenPano panoramas (arXiv 2409.06704 s4); licence/provenance of panoramas not audited against these datasets') for d in ('av2', 'sunrgbd', 'arkitscenes', 'tum')},
    'anycalib': {d: (NOT_LISTED, 'extended OpenPano panoramas (arXiv 2503.12701); keyword scan only') for d in ('av2', 'sunrgbd', 'arkitscenes', 'tum')},
    'depthpro2': {d: (UNVERIFIED, 'campaign report does not list the training data') for d in ('av2', 'sunrgbd', 'arkitscenes', 'tum')},
    'dav2_metric': {d: (UNVERIFIED, 'synthetic metric fine-tuning recalled, not re-verified') for d in ('av2', 'sunrgbd', 'arkitscenes', 'tum')},
    'groundingdino': {d: (NOT_AUDITED, 'web-scale grounding data') for d in ('av2', 'sunrgbd', 'arkitscenes', 'tum')},
    'sam2.1': {d: (NOT_AUDITED, 'SA-1B / SA-V') for d in ('av2', 'sunrgbd', 'arkitscenes', 'tum')},
}

# V6 session-1 heads were fitted on the train bucket of AV2 and SUN RGB-D only (campaign report). LOFO folds exclude the held-out family by construction.
V6_SESSION1_HEAD_TRAINED = {'av2_ring', 'sun_kv1', 'sun_kv2', 'sun_realsense', 'sun_xtion'}

FORBIDDEN_WORDS = ('unseen', 'clean', 'unexposed', 'zero-shot', 'zero shot', 'never seen', 'independent errors')


def label(source, dataset):
    return EXPOSURE[source][dataset]


def v6_head_status(family, fold_held_out=None):
    """Whether the family was in the V6 head's training data. `fold_held_out`: family left out of a LOFO fold (then never trained on)."""
    if fold_held_out is not None and family == fold_held_out:
        return 'held_out_of_this_fold'
    return 'in_session1_head_training_data' if family in V6_SESSION1_HEAD_TRAINED else 'not_in_session1_head_training_data'


def strata(foundation_source_keys, datasets=('av2', 'sunrgbd', 'arkitscenes', 'tum')):
    """Dataset lists per documented-exposure status for the given sources, for stratified reporting. Strata are descriptive; none is called 'unseen'."""
    out = {}
    for d in datasets:
        key = tuple(sorted({EXPOSURE[s][d][0] for s in foundation_source_keys}))
        out.setdefault(key, []).append(d)
    return {'+'.join(k): v for k, v in out.items()}


def check_vocabulary(text):
    t = text.lower()
    bad = [w for w in FORBIDDEN_WORDS if w in t]
    if bad:
        raise ValueError(f'forbidden claim words in {text!r}: {bad}')
    return text


def all_labels():
    for s, d in EXPOSURE.items():
        for k, (st, ev) in d.items():
            yield s, k, st, ev
