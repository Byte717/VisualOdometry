# X39 stage 0 readout (2026-12-30T16:52:53, x39-stage0-v2)

**Verdict: GO**
- consequence: H4 earns its P3 arm: run the 2x2 (p3x_exif_consensus, _focal, _priv, _priv_focal) as configured.
- reasons: none
- primary (diagonal, T): de-biased F = median |r| = 0.0988 [0.08916, 0.10944] (>= 0.08); S = share |r| >= 0.087 = 0.537 [0.50695, 0.56585] (>= 0.3); raw F 0.08781, raw S 0.5029; class biases {'phone': -0.0045, 'ilc': 0.22868, 'compact_other': 0.09562, 'unknown': -0.01433}; robust (interval lower bounds pass): True
- scenarios (status, de-biased F/S, raw F/S, photos):
  - diagonal on T: GO, 0.0988/0.537, raw 0.08781/0.5029, n 32917
  - diagonal on T_minus_close_focus: GO, 0.09431/0.5242, raw 0.08273/0.4859, n 28602
  - width_43 on T: GO, 0.09871/0.5368, raw 0.09713/0.5378, n 32917
  - width_43 on T_minus_close_focus: GO, 0.0944/0.5243, raw 0.09033/0.5133, n 28602
- per class (E share, T share, raw F, de-biased F, bias): {"phone": {"E_share": 0.5847, "T_share": 0.5807, "T_photos": 19116, "median_signed": -0.0045, "raw_F": 0.06097, "F": 0.06122}, "ilc": {"E_share": 0.2848, "T_share": 0.2838, "T_photos": 9343, "median_signed": 0.22868, "raw_F": 0.24024, "F": 0.23643}, "compact_other": {"E_share": 0.0929, "T_share": 0.0943, "T_photos": 3105, "median_signed": 0.09562, "raw_F": 0.13271, "F": 0.13349}, "unknown": {"E_share": 0.0375, "T_share": 0.0411, "T_photos": 1353, "median_signed": -0.01433, "raw_F": 0.07382, "F": 0.07309}}
- notes: de-biased F passes overall but not on phones: the signal is ILC-driven (review F8; the mark is unchanged)
- sensitivities: {"T_minus_consensus": {"F": 0.07119, "S": 0.4285, "raw_F": 0.06868, "raw_S": 0.4198, "status": "DROP", "photos": 28205}, "T_32": {"F": 0.23262, "S": 0.8205, "raw_F": 0.23094, "raw_S": 0.7193, "status": "GO", "photos": 9469}, "T_minus_ultrawide_lt20": {"F": 0.09771, "S": 0.5353, "raw_F": 0.08706, "raw_S": 0.5002, "status": "GO", "photos": 32338}, "width_43_phones_only": {"F": 0.09881, "S": 0.537, "raw_F": 0.09685, "raw_S": 0.5363, "status": "GO", "photos": 32917}, "T_minus_close_focus_exif_only": {"F": 0.09853, "S": 0.536, "raw_F": 0.08755, "raw_S": 0.5021, "status": "GO", "photos": 32813}, "model_equal_F": 0.08835}
- EXIF noise floor (context): {"groups": 2327, "photos": 22493, "groups_with_spread": 166, "median_abs_dev": 0.0, "p90_abs_dev": 0.0, "mean_abs_dev": 0.01281, "rounding_typical_median": 0.00962, "width_vs_diagonal_on_43": 0.03928}; de-biased F minus the repeated-settings floor: 0.0988
- sets: E 38757, L 38677, T 32917 (4328 camera models), T-C 28205, T minus close focus 28602; coverage L/E 0.9979; close-focus sources {"exif_distance_T": 240, "depth_fallback_T": 32677, "unchecked_T": 0, "flagged_T": 4315}
- controls hold: True

## Median |rho| on T (all), ln units

- moge2: 0.11027 [0.10176, 0.11941], signed 0.07448, n 32917
- metricanything_pointmap: 0.10384 [0.09788, 0.11031], signed 0.04308, n 32917
- foundationgeo: 0.13876 [0.13223, 0.14616], signed -0.01845, n 32917
- unik3d: 0.10764 [0.10187, 0.11313], signed 0.03881, n 32917
- unidepth_v2: 0.09587 [0.08863, 0.10319], signed 0.01128, n 32917
- ens: 0.08781 [0.08063, 0.09581], signed 0.02496, n 32917
- moge2_vitb: 0.14519 [0.135, 0.15552], signed 0.1125, n 32917
- ens_resid: 0.0988 [0.08906, 0.10954], signed 0.0, n 32917

## Movement if the focal were EXIF (median |a rho| as %, share >= 5%), central a; hypothetical K-mode response (RULES section 6)

- moge2 (a 0.76): 8.74%, share 0.6553 [0.63548, 0.67338]
- metricanything_pointmap (a 0.73): 7.88%, share 0.6346 [0.61965, 0.64881]
- foundationgeo (a 0.75): 10.97%, share 0.7396 [0.72895, 0.75017]
- unik3d (a 0.64): 7.13%, share 0.6156 [0.5999, 0.63071]
- unidepth_v2 (a 0.63): 6.23%, share 0.5702 [0.5464, 0.59227]
- moge2_vitb (a 0.75): 11.5%, share 0.7286 [0.71297, 0.74301]
- ens_target (a None): 6.4%, share 0.5717 [0.54812, 0.59469]
- h4_student (a 0.75): 6.81%, share 0.5875 [0.56466, 0.60964]

## Trust rules (share of L flagged; test = flagged minus unflagged median |rho_ens|)

- acq_breach (hard): 0.0, test None [None, None], unchecked 0
- ratio_outlier (hard): 0.0237, test 0.0364 [0.00791, 0.05938], unchecked 5996
- phone_f35_not_module (hard): 0.0218, test 0.02204 [-0.00763, 0.0485], unchecked 2596
- aspect_not_native (hard): 0.0176, test 0.06543 [0.0385, 0.08597], unchecked 2728
- software_other (hard): 0.1131, test 0.00762 [0.00028, 0.01748], unchecked 0
- fisheye_lens (hard): 0.0, test None [None, None], unchecked 37114
- any_hard (hard): 0.1489, test 0.01327 [0.00535, 0.0228], unchecked 0
- inferred_crop_factor (soft): 0.1395, test -0.01208 [-0.0292, 0.00562], unchecked 0
- downsized_after_capture (soft): 0.0096, test 0.06117 [0.03843, 0.09654], unchecked 0
- exif_dims_missing (soft): 0.6742, test -0.00824 [-0.02762, 0.00461], unchecked 0
- small_camera_group (soft): 0.1465, test -0.00357 [-0.07133, 0.00829], unchecked 0
- ultrawide_lt20 (soft): 0.0217, test 0.06025 [0.05224, 0.07225], unchecked 0
- close_focus (survival (the verdict must survive excluding it)): 0.1373, test 0.05691 [0.05096, 0.06259], unchecked 80
- close_focus_exif (close focus, EXIF part): 0.0102, test 0.04792 [0.02502, 0.06618], unchecked 0
- near_scene_depth (close focus, teacher-depth part (used only without an EXIF distance)): 0.1277, test 0.05737 [0.05134, 0.06375], unchecked 0
- consensus_outlier (consensus (flag only)): 0.1494, test 0.46794 [0.45631, 0.48127], unchecked 0

K-direct: {}
