import json
import os


def main(argc: int, *argv: str) -> int:
    here = os.environ['TWIN_OUT']
    items = json.load(open(here + '/items.json'))
    files_read = [
        'research_autonomy/audits/A1_replication/recompute/TASKS.json',
        'research_autonomy/audits/A1_replication/LIST.json (my 50 rows)',
        'research_autonomy/audits/A1_replication/LIST.md (lines 1-36: list making, kinds, tolerances, blindness; lines 1101-1110)',
        'research_autonomy/reports/PAPER_DRAFT.md (lines 60-175, 229-242 Table 4, 295-302, 510-625)',
        'research_autonomy/results/dimed_errors/README.md',
        'research_autonomy/results/dimed_errors/errors_44runs.npz',
        'research_autonomy/results/x22/records.jsonl.gz',
        'research_autonomy/results/x22/log.txt (head and CMD/EXIT lines)',
        'research_autonomy/results/x17/records.jsonl',
        'research_autonomy/results/x17/log.txt',
        'research_autonomy/experiments/R2/PROTOCOL.md (to learn which TUM-Ref run is loader-cut)',
        'research_autonomy/experiments/X17_feeding_steps/SPEC.md (to learn the photo list cohort_v1.json and setting names)',
        'research_autonomy/experiments/X16_benchmark_cutouts/SPEC_hammer.md (whether the HAMMER check ran a depth model)',
        'research_autonomy/experiments/X16_benchmark_cutouts/lens_hammer.jsonl.gz and lens_eth3d.jsonl.gz (first record only, structure)',
        'research_autonomy/results/r4_C1/dimed_ensemble.tgz (member names only)',
        'research_autonomy/local_archive/cited_scratch_2026-12-24.tar.gz (member names only, grep tum/dimed/parity)',
        'research_reset/experiments/E020_camera_consistency/records_moge2_vitl.jsonl, records_metricanything.jsonl, records_foundationgeo.jsonl, records_unidepthv2.jsonl, model_*.json',
        'research_reset/experiments/E001_foundation_diagnostics/records_moge2_vitl.jsonl (first record only)',
        'research_reset/third_party/THIRD_PARTY.json',
        'research_reset/DATASET_MANIFEST.json (top-level keys only)',
        'research_reset/manifests/real_samples_s3.json (structure only)',
        'research_reset/README.md (grep for sample ids, no hit)',
        'DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json',
        'DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1_rowmap.json (structure)',
        '~/.claude/.../memory/ilab-access.md (how to use ilab)',
        'iLab /common/users/$USER/vo/data/moge_eval/*/**/meta.json (all 4,406; copied to ilab/moge_eval_meta.tsv)',
        'iLab /common/users/$USER/vo/data/mb/*/index.jsonl and *.npz (array header shapes and K only; ilab/mb_shapes.jsonl)',
        'iLab /common/users/$USER/vo/results/mb/*/moge2.jsonl (copied to ilab/mb/)',
        'iLab /common/users/$USER/vo/results/tumref/*.jsonl and results/tumref_eval/*.jsonl (copied to ilab/)',
        'iLab /common/users/$USER/vo/data/g1/{zedd,rellis,fiord}/index.jsonl and npz (K, shape; ilab/g1_K.jsonl)',
        'iLab /common/users/$USER/vo/data/{zedd,rellis,fiord}/panel/*.npz (K, shape; ilab/panel_K.jsonl)',
        'iLab /common/users/$USER/vo/data/TUM-Ref/manifest.json',
        'iLab directory listings (results/, data/, x16, x17, x22, dry/tumref, weights/hf/hub) and tar member listings of res.tar, blockD.tar, r3s.tgz, r3n.tar, g1arms.tar, r4lens.tgz, b_score.tgz; grep of json/jsonl for the key metric_scale',
        'other sessions scratchpads under /private/tmp/claude-501/s/: directory names only (dimed_restored, antigravity-tech__DIMED); no file content opened',
    ]
    ambiguities = [
        "Table S5 'middle photo': read as the median over the set's photos of each quantity separately; alternative = the photo with the median turn (changes only DDAD's share: 87.19 instead of 83.97).",
        "Table S5 'share of the field of the stored photo': primary = share of the stored photo's pixel area inside the cut. Alternatives reported per cell: own_plane (cut area in the turned tangent plane / stored area in its own tangent plane), turned, solid angle, width only. The readings differ by up to 3 points on DDAD and iBims-1 and by 10 points (solid angle) on KITTI.",
        'ZEDD/RELLIS-3D/FIORD stored K is in pixels; normalized by dividing by width/height (the stored loader outputs use the same convention). With a +0.5 px pixel-centre convention the FIORD turn is .000 instead of .055, RELLIS-3D 1.723 instead of 1.735, ZEDD .623 instead of .612.',
        "Counts derived from printed bounds (L99.w1 '1.7 or less', L99.w2/L590.w1 'within .0005'): compared at the printed precision as primary; strict comparison as alternative (L99.w1: 7, L99.w2: 3, L590.w1: 2), because RELLIS-3D's turn is 1.735 and MetricAnything and FoundationGeo-1.1 without camera have .000515.",
        "L590.1/L590.2: 'to within .001/.014 for the middle photo' read as the largest per-set median of |e_ours - e_published| (our MoGe-2 without normals, iLab results/mb, against published moge2); pooled median and the normals-version comparison as alternatives.",
        "L592.*: 'move by' read as median over photos of |e_uncut - e_cut| with both runs ours; the published TUM-Ref errors were not available. |median signed| as alternative.",
        'L592.3: MoGe-2 version read as the one without normals (section 3.2/5); normals version as alternative (.030).',
        'L578.w1/w2: the time of the 24 Dec look at the loader is not in a raw record; counted by run dates (X17 and X22 are the only depth-model runs dated 24 Dec).',
    ]
    notes = ('No row of this part has an interval, so no bootstrap was run. Stored place labels: errors_44runs.npz gives '
             'KITTI 28, ETH3D 10, HAMMER 7, DIODE 20, iBims-1 100 places as in Table 4; for NYUv2 and DDAD it stores one label '
             'per photo (654, 1000); the blocks of section 3.1 (8 photo numbers, 80 frame numbers) give 157 and 50 as in Table 4. '
             'ZEDD 46, RELLIS-3D 20, FIORD 4 scene labels, as in Table 4. TUM-Ref: one scene label in all records. '
             'Two rows (L590.8, L590.w3) cannot be recomputed: the published per-photo TUM-Ref errors of [1] are not stored in any raw file found locally or on iLab. '
             'The loader was not read (no *.py of the repository opened); it was reimplemented from the S8 description and validated against the stored loader outputs on every photo. '
             'Geometry (geom.py): stored-photo intrinsics normalized by width and height (MoGe benchmark meta.json; for ZEDD/RELLIS-3D/FIORD the stored panel K divided by width and height); '
             'turn = angle between the optical axis and the ray K^-1[0.5, 0.5, 1]; the minimal rotation of that ray onto the axis; cut = largest centred rectangle of the set shape '
             '(NYUv2 640x480, KITTI 750x375, ETH3D 2048x1365, iBims-1 640x480, DDAD 1400x700, DIODE 1024x768, HAMMER 1664x832, ZEDD 1024x683, RELLIS-3D 1024x640, FIORD 1024x768; '
             'shapes read from the X22 cut-photo records and the stored loader outputs) inside the turned field of the stored photo. The cut field width equals the stored loader outputs '
             '(iLab data/mb for the seven benchmarks, data/g1 for the later sets) to a relative 1e-6 on every photo (ETH3D 7e-4, because data/mb used 1024x683). '
             'Photos: the 4,325 of errors_44runs.npz (ETH3D without the three locked scenes) and 46/200/92 of ZEDD/RELLIS-3D/FIORD (data/g1 index).')
    out = dict(group='G09_s8_cuts', task='G09_s8_cuts__a', items=items, files_read=files_read,
               ambiguities=ambiguities, notes=notes)
    json.dump(out, open(here + '/recomputed.json', 'w'), indent=1, ensure_ascii=False)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
