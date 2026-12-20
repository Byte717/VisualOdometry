"""Writes ../MODEL_FEASIBILITY.csv from the curated records below.
Every cell is either (V) verified on 2026-12-17 from a primary source named in `evidence`, (I) inferred (the inference is stated), or 'not verified'.
No weights were downloaded and no model was executed to produce this table; Python-3.9 statements about transformers-native classes come from importing the
class names in the installed transformers 4.57.6 (no weights loaded)."""
import csv
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / 'MODEL_FEASIBILITY.csv'

COLS = ['id', 'tier', 'category', 'name', 'official_repo', 'checkpoint_source', 'paper', 'paper_date', 'public_release_evidence', 'license_code', 'license_weights', 'params',
        'download_size', 'py39_env_status', 'cpu_mps_status', 'linux_cuda_status', 'intermediate_features', 'required_preprocessing', 'needs_known_intrinsics', 'single_rgb_only',
        'eng_complexity_1to5', 'training_exposure_AV2_ARKit_SUN_TUM', 'expected_independence_from_MoGe2_FG', 'access_gating', 'recommended_pilot', 'evidence']

R = []


def add(**k):
    R.append({c: k.get(c, 'not verified') for c in COLS})


# ---------------------------------------------------------------- reference: the existing foundations
add(id='REF1', tier='reference', category='existing foundation', name='MoGe-2 ViT-B / ViT-L (A.vitb / A.vitl)', official_repo='microsoft/MoGe', checkpoint_source='HF Ruicheng/moge-2-*',
    paper='arXiv 2507.02546', paper_date='2025-07', public_release_evidence='repo created 2024-09-23 (GitHub API); HF moge-2-vitl-normal created 2025-06-10',
    license_code='see repo (GitHub API: NOASSERTION)', license_weights='cc-by-nc-sa-4.0 (HF card, vitl-normal)', params='ViT-L ~0.33 B (campaign report)', download_size='see campaign ledger',
    py39_env_status='works (campaign)', cpu_mps_status='MPS fp32 works (campaign)', linux_cuda_status='yes', intermediate_features='point map, scale, DINOv2 tokens (cached)',
    required_preprocessing='campaign cache', needs_known_intrinsics='no (solver focal)', single_rgb_only='yes', eng_complexity_1to5='0 (already integrated)',
    training_exposure_AV2_ARKit_SUN_TUM='TRAINED ON Argoverse2 (7.1 % sampling weight, LiDAR, metric) and ARKitScenes (8.3 %, listed as SfM, metric); no SUN RGB-D or TUM listing found (V: arXiv 2507.02546 HTML, 24 training datasets)',
    expected_independence_from_MoGe2_FG='-', access_gating='none', recommended_pilot='-', evidence='arXiv 2507.02546 HTML training-data table (fetched 2026-12-17)')
add(id='REF2', tier='reference', category='existing foundation', name='FoundationGeo-1.1', official_repo='see campaign (patched source in scratch)', checkpoint_source='FoundationGeo-1.1.pt (scratch)',
    paper='arXiv 2607.11588 (ECCV 2026)', paper_date='2026-07-15 (v3)', public_release_evidence='campaign report', license_code='MIT (campaign report)', license_weights='MIT (campaign report)', params='314 M (campaign report)',
    download_size='1.2 GB (scratch)', py39_env_status='works after 2 source patches (campaign)', cpu_mps_status='MPS fp32 works (campaign)', linux_cuda_status='yes', intermediate_features='cached', required_preprocessing='campaign cache',
    needs_known_intrinsics='no', single_rgb_only='yes', eng_complexity_1to5='0',
    training_exposure_AV2_ARKit_SUN_TUM='TRAINED ON Argoverse2 (1.5 M frames) and ARKitScenes (441 K); no SUN RGB-D / TUM listing found (V: arXiv 2607.11588 HTML Table 1)',
    expected_independence_from_MoGe2_FG='-', access_gating='none', recommended_pilot='-', evidence='arXiv 2607.11588 HTML Table 1 (fetched 2026-12-17)')

# ---------------------------------------------------------------- A. independent perspective calibration / gravity
add(id='C1', tier='A-primary', category='single-image calibration + gravity', name='GeoCalib (pinhole; also distorted variant)', official_repo='github.com/cvg/GeoCalib',
    checkpoint_source='GitHub release v1.0: geocalib-pinhole.tar, geocalib-distorted.tar (116.1 MB each); torch.hub entry', paper='arXiv 2409.06704 (ECCV 2024)', paper_date='2024-09-10',
    public_release_evidence='repo created 2024-09-05; release v1.0 published 2024-09-08; last push 2026-10-29 (GitHub API)', license_code='Apache-2.0 (LICENSE read)', license_weights='not separately stated (repo licence assumed; verify)',
    params='~29 M fp32 (I: 116 MB file; MSCAN/SegNeXt-B-sized channels [64,128,320,512] in modules.py)', download_size='116 MB per variant',
    py39_env_status='requires-python >=3.9 (V). Imports torch, torchvision, opencv, kornia; kornia is NOT in the shared env (needs authorisation to install or vendoring)',
    cpu_mps_status='README example: cuda if available else cpu (V). MPS untested', linux_cuda_status='yes (documented)',
    intermediate_features='per-pixel Perspective Field (up-vector + latitude) with learned confidences; gravity (roll,pitch), focal, optional k1; LM-optimiser uncertainties (paper s3.2)',
    required_preprocessing='RGB tensor in [0,1]; internal resizing not verified; optional priors for focal or gravity', needs_known_intrinsics='no (priors optional)', single_rgb_only='yes',
    eng_complexity_1to5='2', training_exposure_AV2_ARKit_SUN_TUM='trained on OpenPano (2.6 k public panoramas, ~42 k synthetic crops); none of the four V6 datasets (V: arXiv 2409.06704 s4)',
    expected_independence_from_MoGe2_FG='high: line/vanishing/perspective-field cues, no metric-depth supervision, camera-agnostic synthetic crops',
    access_gating='none', recommended_pilot='A (primary calibrator + gravity)', evidence='GitHub API; README; pyproject.toml; requirements.txt; arXiv 2409.06704 HTML')
add(id='C2', tier='A-primary', category='single-image calibration', name='AnyCalib (anycalib_pinhole / gen / edit / dist)', official_repo='github.com/javrtg/AnyCalib',
    checkpoint_source='GitHub release v1.0.0 (anycalib_*.pt, 1281.2 MB each); HF javrtg/AnyCalib (same files)', paper='arXiv 2503.12701 (ICCV 2025)', paper_date='2025-03 (ICCV 2025)',
    public_release_evidence='repo created 2025-03-17; release v1.0.0 2025-03-17; HF repo created 2025-09-11', license_code='Apache-2.0 (GitHub API)', license_weights='apache-2.0 (HF card)',
    params='~320 M fp32 (I: 1.28 GB file; DINOv2 ViT-L backbone + light DPT decoder per paper)', download_size='1.28 GB per variant',
    py39_env_status='requires-python >=3.10; source uses PEP-604 annotations (dict | None) -> needs a __future__-annotations patch or py>=3.10 (patch effort small, not attempted). Dependencies: torch only (+ optional xformers); huggingface_hub already installed',
    cpu_mps_status='plain PyTorch; device taken from the input tensor; README example uses CUDA; CPU/MPS untested', linux_cuda_status='yes; ~25 ms/image on RTX 4090 (paper)',
    intermediate_features='dense FoV field (~320^2 rays), closed-form + RANSAC/LM intrinsics for pinhole / Brown-Conrady / Kannala-Brandt; DINOv2 tokens',
    required_preprocessing='resize + centre-crop to training resolution/aspect (handled in code, with focal/principal-point correction)', needs_known_intrinsics='no', single_rgb_only='yes',
    eng_complexity_1to5='2-3', training_exposure_AV2_ARKit_SUN_TUM='extended OpenPano panoramas (+ lens data); no AV2/SUN/ARKit/TUM mention found (V: keyword scan of arXiv 2503.12701 HTML; not an exhaustive audit)',
    expected_independence_from_MoGe2_FG='high; robust to crop/stretch and dolly-zoom by design (paper)', access_gating='none', recommended_pilot='A (second opinion; zoom/crop robustness)',
    evidence='GitHub API/releases; HF API; README; pyproject.toml; arXiv 2503.12701 HTML')
add(id='C3', tier='A-backup', category='single-image calibration + gravity', name='Perspective Fields (ParamNet 360Cities+EDINA, GSV variants)', official_repo='github.com/jinlinyi/PerspectiveFields',
    checkpoint_source='README table links (hosting and sizes not verified)', paper='arXiv 2212.03239 (CVPR 2023)', paper_date='2022-12-06', public_release_evidence='repo created 2022-11-30; release v1.0.0 2024-04-20 (no assets); last push 2024-11-02',
    license_code='Adobe Research License (non-commercial research use; LICENSE read)', license_weights='same licence (assumed)', params='not verified', download_size='not verified',
    py39_env_status='README: python >=3.8; deps include pyequilib==0.3.0, albumentations, omegaconf, timm, opencv-contrib (not installed here)', cpu_mps_status='README example calls .cuda(); CPU/MPS would need edits (not attempted)',
    linux_cuda_status='yes (README: torch 1.10 / CUDA 11.3 era)', intermediate_features='up-vector + latitude fields; roll, pitch, vFoV (+ principal point in uncentred variants)', required_preprocessing='not verified',
    needs_known_intrinsics='no', single_rgb_only='yes', eng_complexity_1to5='3', training_exposure_AV2_ARKit_SUN_TUM='360Cities, EDINA, GSV panoramas; no overlap expected (not audited)',
    expected_independence_from_MoGe2_FG='high but redundant with GeoCalib (GeoCalib builds on Perspective Fields)', access_gating='none', recommended_pilot='no (fallback if GeoCalib gravity fails)',
    evidence='GitHub API; README; setup.py; requirements.txt; LICENSE')
add(id='C4', tier='A-backup', category='single-image calibration', name='WildCamera (Tame a Wild Camera)', official_repo='github.com/shngjz/WildCamera', checkpoint_source='asset/download_wildcamera_checkpoint.sh (hosting, size not verified)',
    paper='arXiv 2306.10988 (NeurIPS 2023)', paper_date='2023-06', public_release_evidence='repo created 2023-06-12; last push 2023-12-28; no releases', license_code='Apache-2.0 (GitHub API)', license_weights='not verified', params='not verified', download_size='not verified',
    py39_env_status='README pins torch 1.13 + mmcv==2.0.0 + timm; mmcv not installed -> not runnable without installs', cpu_mps_status='not verified', linux_cuda_status='yes (CUDA 11.6 era)',
    intermediate_features='incidence field; 4-DoF intrinsics', required_preprocessing='not verified', needs_known_intrinsics='no', single_rgb_only='yes', eng_complexity_1to5='4',
    training_exposure_AV2_ARKit_SUN_TUM='trained on 9 calibrated datasets; ARKitScenes appears in its benchmark tables (training-split membership not determined)', expected_independence_from_MoGe2_FG='medium; older, mmcv stack',
    access_gating='none', recommended_pilot='no', evidence='GitHub API; README; arXiv 2306.10988 HTML')
add(id='C5', tier='A-reference', category='single-image calibration (metric-depth lineage)', name='Depth Pro 2 L focal estimator', official_repo='Apple (apple/DepthPro2-L, -focal on HF; see campaign report)', checkpoint_source='HF (campaign report)',
    paper='arXiv 2611.26603', paper_date='2026-11-20', public_release_evidence='campaign report (HF/GitHub APIs, 2026-12-16)', license_code='Apple AMLR (research only)', license_weights='Apple AMLR (research only)',
    params='357 M incl. 23.5 M focal estimator', download_size='1.43 GB (weights deleted at session-1 closeout; re-download needed)', py39_env_status='needed 3 source patches + timm via pip --target (campaign)',
    cpu_mps_status='MPS fp32 worked (campaign)', linux_cuda_status='yes', intermediate_features='focal estimator head + depth', required_preprocessing='campaign', needs_known_intrinsics='no', single_rgb_only='yes',
    eng_complexity_1to5='1 (already integrated; outputs exist)', training_exposure_AV2_ARKit_SUN_TUM='not verified', expected_independence_from_MoGe2_FG='high on dev (zero correlation of y* with ViT-L/FG, V615)',
    access_gating='none', recommended_pilot='A (free third focal on the 581 cached dev views: manifests/dp2focal.jsonl)', evidence='campaign report; manifests/dp2focal.jsonl; V615')

# ---------------------------------------------------------------- B. independent metric-depth lineages
add(id='M1', tier='C-primary', category='single-image metric reconstruction (disjoint training mix)', name='MapAnything (Apache-2.0 variant: map-anything-apache; NC variant: map-anything)', official_repo='github.com/facebookresearch/map-anything',
    checkpoint_source='HF facebook/map-anything-apache (apache-2.0) and facebook/map-anything (cc-by-nc-4.0); model.safetensors 4,914 MB', paper='arXiv 2509.13414', paper_date='2025-09',
    public_release_evidence='repo created 2025-09-04; HF repos created 2025-09-08; last push 2026-12-12', license_code='Apache-2.0 (LICENSE read)', license_weights='apache-2.0 (apache variant); cc-by-nc-4.0 (default variant) (HF cards)',
    params='1.228 B (HF safetensors metadata)', download_size='4.91 GB', py39_env_status='requires-python >=3.10 (pyproject); README conda python=3.12; deps incl. uniception==0.1.7, hydra-core, rerun-sdk, trimesh -> NOT usable in the 3.9 shared env (no new venv allowed)',
    cpu_mps_status='README: cuda if available else cpu; MPS untested; ~5 GB fp32 weights', linux_cuda_status='yes', intermediate_features='metric depth, pointmaps, intrinsics, metric_scaling_factor, confidence; encoder/fusion tokens',
    required_preprocessing='images through its own loader; geometric inputs optional', needs_known_intrinsics='no (optional input)', single_rgb_only='yes (single-view metric reconstruction is documented; single-image accuracy not verified)',
    eng_complexity_1to5='4 (environment) ', training_exposure_AV2_ARKit_SUN_TUM='no ARKit/SUN/TUM/Argoverse string in the paper HTML (V keyword scan); 13-dataset mix includes ScanNet++, BlendedMVS, MegaDepth, synthetic sets (I: from recollection, not re-verified)',
    expected_independence_from_MoGe2_FG='plausibly high (disjoint training mix, different architecture and objective); unmeasured', access_gating='none',
    recommended_pilot='C (only if an environment decision is made); otherwise use M4/M5', evidence='GitHub API; README; pyproject.toml; HF API; arXiv 2509.13414 HTML')
add(id='M2', tier='C-conditional', category='metric depth + own camera module', name='UniDepthV2 ViT-L / B / S', official_repo='github.com/lpiccinelli-eth/UniDepth', checkpoint_source='HF lpiccinelli/unidepth-v2-vitl14 (1,415 MB), -vitb14 (458 MB), -vits14 (137 MB)',
    paper='arXiv 2502.20110', paper_date='2025-02', public_release_evidence='repo created 2024-03-25; HF vitl14 created 2024-06-12, last modified 2025-02-28; vitb14/vits14 V2 repos 2025-02-28', license_code='CC BY-NC 4.0 (LICENSE read)',
    license_weights='not stated on the HF cards (repo licence assumed)', params='353.8 M / 114.4 M / 34.2 M (HF safetensors metadata)', download_size='1.42 GB / 0.46 GB / 0.14 GB',
    py39_env_status='README: Python 3.10+, CUDA 11.8+ ("not hard requirements, not tested otherwise"); 3.9 not verified', cpu_mps_status='not verified', linux_cuda_status='yes',
    intermediate_features='metric depth, intrinsics (own camera module), confidence, DINOv2 tokens', required_preprocessing='not verified', needs_known_intrinsics='no (optional)', single_rgb_only='yes',
    eng_complexity_1to5='3', training_exposure_AV2_ARKit_SUN_TUM='TRAINED ON Argoverse2 and ARKit-Scenes (V: dataset list in arXiv 2502.20110); SUN RGB-D is a test benchmark; TUM appears only in a qualitative figure',
    expected_independence_from_MoGe2_FG='partial: different recipe, but shares AV2/ARKit exposure -> use only SUN RGB-D and TUM families as clean evidence', access_gating='none',
    recommended_pilot='C (conditional arm on unexposed families only)', evidence='GitHub API; README; HF API; arXiv 2502.20110 HTML')
add(id='M3', tier='C-conditional', category='metric depth (canonical-camera, needs focal)', name='Depth Anything 3 Metric-Large (DA3METRIC-LARGE); nested/giant NC variants', official_repo='github.com/ByteDance-Seed/Depth-Anything-3',
    checkpoint_source='HF depth-anything/DA3METRIC-LARGE (apache-2.0, 1,337 MB); DA3-LARGE / DA3NESTED-GIANT-LARGE are cc-by-nc-4.0', paper='arXiv 2511.10647', paper_date='2025-11', public_release_evidence='repo created 2025-11-12; HF created 2025-11-13; last push 2026-07-27',
    license_code='Apache-2.0 (GitHub API)', license_weights='apache-2.0 (DA3METRIC-LARGE card)', params='334 M (HF metadata)', download_size='1.34 GB', py39_env_status='README: extras need python>=3.10; core 3.9 not verified',
    cpu_mps_status='not verified', linux_cuda_status='yes', intermediate_features='depth (canonical), rays/intrinsics (any-view models)', required_preprocessing='not verified',
    needs_known_intrinsics='yes for metric scale (campaign note: depth x f/300) -> pair with a calibrator in unknown-camera mode', single_rgb_only='yes (given a focal)', eng_complexity_1to5='3',
    training_exposure_AV2_ARKit_SUN_TUM='TRAINED ON ArkitScenes and Argoverse (V: arXiv 2511.10647 Table 1 / data list); SUN-RGBD, DIODE etc. are evaluation sets',
    expected_independence_from_MoGe2_FG='partial (shares AV2/ARKit exposure)', access_gating='none', recommended_pilot='C (conditional; interacts with pilot A)', evidence='GitHub API/README; HF API; arXiv 2511.10647 HTML; campaign report')
add(id='M4', tier='C-primary-local', category='metric depth, transformers-native', name='Depth Anything V2 Metric Indoor-Large / Outdoor-Large (-hf)', official_repo='github.com/DepthAnything/Depth-Anything-V2 (HF conversion in transformers)',
    checkpoint_source='HF depth-anything/Depth-Anything-V2-Metric-{Indoor,Outdoor}-Large-hf (1,341 MB each)', paper='NeurIPS 2024 (arXiv id not re-verified here)', paper_date='2024', public_release_evidence='HF repos created 2024-07-26',
    license_code='see repo', license_weights='outdoor: apache-2.0 (card). indoor: licence field absent in the API response -> verify before use', params='335.3 M (HF metadata)', download_size='1.34 GB each',
    py39_env_status='DepthAnythingForDepthEstimation imports in the installed transformers 4.57.6 on Python 3.9.6 (V)', cpu_mps_status='transformers-native PyTorch; CPU expected; MPS untested', linux_cuda_status='yes',
    intermediate_features='hidden states, predicted depth', required_preprocessing='transformers image processor', needs_known_intrinsics='no (but output is metric only for a typical camera; no focal output)', single_rgb_only='yes',
    eng_complexity_1to5='1-2', training_exposure_AV2_ARKit_SUN_TUM='metric heads fine-tuned on synthetic Hypersim (indoor) / Virtual KITTI (outdoor) (I: recollection, not re-verified); no real-data overlap expected',
    expected_independence_from_MoGe2_FG='medium-high (synthetic-only metric supervision); accuracy on real indoor data unmeasured', access_gating='none', recommended_pilot='C (runs in the existing env; lowest-friction lineage)',
    evidence='HF API; local transformers import test')
add(id='M5', tier='C-secondary', category='metric depth, transformers-native', name='ZoeDepth (Intel/zoedepth-nyu-kitti)', official_repo='transformers ZoeDepthForDepthEstimation', checkpoint_source='HF Intel/zoedepth-nyu-kitti (1,380 MB)', paper='arXiv 2302.12288 (not re-verified)',
    paper_date='2023-02', public_release_evidence='HF created 2024-04-30', license_code='mit (HF card)', license_weights='mit (HF card)', params='345.1 M (HF metadata)', download_size='1.38 GB',
    py39_env_status='ZoeDepthForDepthEstimation imports in transformers 4.57.6 on py3.9.6 (V)', cpu_mps_status='CPU expected; MPS untested', linux_cuda_status='yes', intermediate_features='BEiT-L features, depth', required_preprocessing='transformers processor',
    needs_known_intrinsics='no', single_rgb_only='yes', eng_complexity_1to5='1-2', training_exposure_AV2_ARKit_SUN_TUM='metric heads trained on NYU Depth v2 and KITTI; SUN RGB-D kv1/kv2 are sibling Kinect sensors of NYU (soft exposure)',
    expected_independence_from_MoGe2_FG='medium; older, weaker', access_gating='none', recommended_pilot='no (low expected value)', evidence='HF API; local transformers import test')
add(id='M6', tier='C-reference', category='metric depth (existing)', name='Depth Pro 2 L (depth)', official_repo='Apple (see C5)', checkpoint_source='HF apple/DepthPro2-L', paper='arXiv 2611.26603', paper_date='2026-11-20',
    public_release_evidence='campaign report', license_code='Apple AMLR (research only)', license_weights='Apple AMLR (research only)', params='357 M incl. focal', download_size='1.43 GB', py39_env_status='patched (campaign)', cpu_mps_status='MPS fp32 (campaign)',
    linux_cuda_status='yes', intermediate_features='cached at 581 dev views', required_preprocessing='campaign', needs_known_intrinsics='no', single_rgb_only='yes', eng_complexity_1to5='1',
    training_exposure_AV2_ARKit_SUN_TUM='not verified', expected_independence_from_MoGe2_FG='measured: y* correlation 0.01-0.03 with MoGe-2/FG (V615); implied-correction cue has partial rho 0.34 given the ViT-L head (A03, this review)',
    access_gating='none', recommended_pilot='C (free evidence on cached dev views; no new inference)', evidence='campaign report; this review A03')
add(id='M7', tier='C-conditional', category='metric depth (canonical-camera, needs focal)', name='Metric3D v2 (ViT-S / ViT-L / ViT-g)', official_repo='github.com/YvanYin/Metric3D', checkpoint_source='HF JUGGHM/Metric3D (ViT-S 150 MB, ViT-L 1,648 MB, ViT-g 5,511 MB)',
    paper='Metric3D v2 (TPAMI 2024; arXiv id not re-verified)', paper_date='2024', public_release_evidence='repo created 2023-07-15; last push 2025-03-13', license_code='BSD-2-Clause (LICENSE read)', license_weights='not stated on the HF repo (verify)',
    params='not verified', download_size='1.65 GB (ViT-L)', py39_env_status='not verified', cpu_mps_status='not verified', linux_cuda_status='yes', intermediate_features='depth, normals', required_preprocessing='canonical-camera transform needs a focal',
    needs_known_intrinsics='yes (canonical camera space)', single_rgb_only='yes (given a focal)', eng_complexity_1to5='3', training_exposure_AV2_ARKit_SUN_TUM='not verified (large multi-dataset mix)', expected_independence_from_MoGe2_FG='medium',
    access_gating='none', recommended_pilot='no', evidence='GitHub API; HF API')
add(id='X1', tier='excluded', category='3D foundation (non-metric)', name='VGGT-1B', official_repo='github.com/facebookresearch/vggt', checkpoint_source='HF facebook/VGGT-1B (5,026 MB)', paper='arXiv 2503.11651 (CVPR 2025)', paper_date='2025-03',
    public_release_evidence='repo created 2025-02-18; HF 2025-03-11', license_code='VGGT License v1 (LICENSE.txt read; custom)', license_weights='cc-by-nc-4.0 (HF card) - differs from the repo licence text', params='1.257 B', download_size='5.03 GB',
    py39_env_status='not verified', cpu_mps_status='not verified', linux_cuda_status='yes', intermediate_features='aggregator tokens, point/depth/camera heads', required_preprocessing='not verified', needs_known_intrinsics='no',
    single_rgb_only='yes', eng_complexity_1to5='3', training_exposure_AV2_ARKit_SUN_TUM='not verified', expected_independence_from_MoGe2_FG='n/a: predictions are scale-normalised (UniMetric treats it as needing external scale recovery)',
    access_gating='none', recommended_pilot='no (no metric scale); encoder-probe candidate only', evidence='GitHub API; HF API; UniMetric README')
add(id='X2', tier='excluded', category='MoGe family', name='MoGe-3 (ViT-L 370 M, ViT-G 1.25 B)', official_repo='campaign report', checkpoint_source='HF (campaign report)', paper='arXiv 2607.17967', paper_date='2026-07',
    public_release_evidence='campaign report', license_code='CC-BY-NC-SA 4.0 (campaign report)', license_weights='CC-BY-NC-SA 4.0', params='370 M / 1.25 B', download_size='not verified', py39_env_status='sparse refinement needs FlexGEMM/Triton; "macOS is not supported" (campaign report)',
    cpu_mps_status='unsupported on macOS (campaign report)', linux_cuda_status='yes', intermediate_features='-', required_preprocessing='-', needs_known_intrinsics='no', single_rgb_only='yes', eng_complexity_1to5='5 on macOS',
    training_exposure_AV2_ARKit_SUN_TUM='MoGe lineage (presumably overlapping MoGe-2)', expected_independence_from_MoGe2_FG='low (same lineage)', access_gating='none', recommended_pilot='no', evidence='campaign report')

# ---------------------------------------------------------------- C. recognition / segmentation / VLM (physical object-size evidence)
add(id='S1', tier='B-primary', category='vision-language model (object recognition, size priors, verification)', name='Qwen3-VL-2B / 4B / 8B-Instruct', official_repo='github.com/QwenLM/Qwen3-VL', checkpoint_source='HF Qwen/Qwen3-VL-{2B,4B,8B}-Instruct',
    paper='Qwen3-VL (HF tags cite arXiv 2505.09388, 2502.13923, 2409.12191, 2308.12966; Qwen3-VL report id not verified)', paper_date='n/a', public_release_evidence='HF created 2025-10-11 (4B, 8B), 2025-10-19 (2B)', license_code='Apache-2.0 (GitHub API)', license_weights='apache-2.0 (HF cards)',
    params='2.13 B / 4.44 B / 8.77 B (HF metadata)', download_size='4.3 GB / 8.9 GB / 17.5 GB (bf16 shards)',
    py39_env_status='Qwen3VLForConditionalGeneration imports in the installed transformers 4.57.6 on py3.9.6 (V); no extra package', cpu_mps_status='transformers-native; MPS bf16/fp16 plausible, untested; 32 GB unified memory (V: sysctl) fits 2B/4B comfortably, 8B tightly',
    linux_cuda_status='yes', intermediate_features='hidden states; free-text / JSON outputs incl. 2-D boxes (documented grounding ability, not tested here)', required_preprocessing='dynamic-resolution image patches via processor', needs_known_intrinsics='no',
    single_rgb_only='yes', eng_complexity_1to5='3', training_exposure_AV2_ARKit_SUN_TUM='web-scale, unknown; no metric supervision expected, so exposure matters less', expected_independence_from_MoGe2_FG='very high (language/world knowledge); size-knowledge accuracy of small VLMs is UNMEASURED',
    access_gating='none', recommended_pilot='B (size-prior elicitation and anchor proposals/verification; closed-vocabulary table first)', evidence='GitHub API; HF API; local transformers import test; sysctl hw.memsize=32 GB')
add(id='S2', tier='B-primary', category='open-vocabulary detector', name='GroundingDINO tiny / base (HF)', official_repo='github.com/IDEA-Research/GroundingDINO (HF transformers port)', checkpoint_source='HF IDEA-Research/grounding-dino-{tiny,base}',
    paper='ECCV 2024 (arXiv id not re-verified)', paper_date='2023-03 (arXiv)', public_release_evidence='repo created 2023-03-09; HF created 2023-09-25', license_code='Apache-2.0', license_weights='apache-2.0 (HF cards)', params='172 M / 233 M', download_size='0.69 GB / 0.93 GB',
    py39_env_status='GroundingDinoForObjectDetection imports on py3.9.6 / transformers 4.57.6 (V)', cpu_mps_status='pure-PyTorch deformable attention in the HF port; MPS untested', linux_cuda_status='yes', intermediate_features='boxes, scores, text-image logits',
    required_preprocessing='text prompt of category phrases (<=256 tokens)', needs_known_intrinsics='no', single_rgb_only='yes', eng_complexity_1to5='2', training_exposure_AV2_ARKit_SUN_TUM='n/a (no metric supervision)', expected_independence_from_MoGe2_FG='n/a (recognition only)',
    access_gating='none', recommended_pilot='B (box proposals for the closed vocabulary)', evidence='GitHub API; HF API; local import test')
add(id='S3', tier='B-alternative', category='open-vocabulary detector', name='OWLv2 base / large (HF)', official_repo='transformers Owlv2ForObjectDetection', checkpoint_source='HF google/owlv2-base-patch16-ensemble (620 MB), -large-patch14-ensemble (1,751 MB)',
    paper='NeurIPS 2023 (arXiv id not re-verified)', paper_date='2023', public_release_evidence='HF created 2023-10-13', license_code='Apache-2.0', license_weights='apache-2.0 (HF cards)', params='155 M / 438 M', download_size='0.62 / 1.75 GB',
    py39_env_status='Owlv2ForObjectDetection imports (V)', cpu_mps_status='CPU expected; MPS untested', linux_cuda_status='yes', intermediate_features='boxes, objectness, class embeddings', required_preprocessing='square padding + text queries',
    needs_known_intrinsics='no', single_rgb_only='yes', eng_complexity_1to5='2', training_exposure_AV2_ARKit_SUN_TUM='n/a', expected_independence_from_MoGe2_FG='n/a', access_gating='none', recommended_pilot='B (alternative detector; use if GroundingDINO is unreliable on MPS)',
    evidence='HF API; local import test')
add(id='S4', tier='B-primary', category='promptable segmentation', name='SAM 2.1 hiera-large / base-plus (HF)', official_repo='transformers Sam2Model (facebookresearch/sam2)', checkpoint_source='HF facebook/sam2.1-hiera-large (898 MB), -base-plus (323 MB)',
    paper='arXiv id not re-verified', paper_date='2024', public_release_evidence='HF created 2024-09-24', license_code='Apache-2.0', license_weights='apache-2.0 (HF cards)', params='224 M / 81 M', download_size='0.90 / 0.32 GB',
    py39_env_status='Sam2Model imports (V)', cpu_mps_status='CPU expected; MPS untested', linux_cuda_status='yes', intermediate_features='mask logits, IoU scores', required_preprocessing='box prompts from the detector', needs_known_intrinsics='no', single_rgb_only='yes',
    eng_complexity_1to5='2', training_exposure_AV2_ARKit_SUN_TUM='n/a', expected_independence_from_MoGe2_FG='n/a', access_gating='none', recommended_pilot='B (instance masks for extent measurement)', evidence='HF API; local import test')
add(id='S5', tier='excluded-locally', category='promptable concept segmentation', name='SAM 3 / SAM 3.1', official_repo='github.com/facebookresearch/sam3', checkpoint_source='HF facebook/sam3 (3,440 MB, gated: manual), facebook/sam3.1 (3,503 MB, gated: manual)', paper='not verified', paper_date='2025-11 (HF created 2025-11-07)',
    public_release_evidence='repo created 2025-07-17; last push 2026-12-15', license_code='SAM License (custom; read)', license_weights='SAM License ("other"; gated manual approval)', params='860 M (HF metadata)', download_size='3.44 GB',
    py39_env_status='README: Python >=3.12, PyTorch >=2.7, CUDA GPU >=12.6; transformers 4.57.6 has no Sam3 class (V) -> not usable on this Mac/env', cpu_mps_status='CUDA required by README', linux_cuda_status='yes',
    intermediate_features='masks, boxes, concept scores', required_preprocessing='noun-phrase prompts', needs_known_intrinsics='no', single_rgb_only='yes', eng_complexity_1to5='5 here', training_exposure_AV2_ARKit_SUN_TUM='n/a',
    expected_independence_from_MoGe2_FG='n/a', access_gating='manual approval on HF (owner action; must not be bypassed)', recommended_pilot='no locally; GPU-campaign option (used by MAGE and UniMetric)', evidence='GitHub API; README; HF API; LICENSE')
add(id='S6', tier='B-optional', category='semantic segmentation (floor / wall / ceiling / person)', name='Mask2Former Swin-L ADE20K semantic', official_repo='transformers Mask2FormerForUniversalSegmentation', checkpoint_source='HF facebook/mask2former-swin-large-ade-semantic (866 MB)', paper='CVPR 2022 (arXiv id not re-verified)', paper_date='2021-12',
    public_release_evidence='HF created 2023-01-05', license_code='see repo', license_weights='"other" (HF card; verify before use)', params='216 M', download_size='0.87 GB', py39_env_status='class imports (V)', cpu_mps_status='CPU expected; MPS untested', linux_cuda_status='yes',
    intermediate_features='class masks (floor, ceiling, wall, person, door, ...)', required_preprocessing='transformers processor', needs_known_intrinsics='no', single_rgb_only='yes', eng_complexity_1to5='2', training_exposure_AV2_ARKit_SUN_TUM='ADE20K (SUN-derived scenes possible; no depth supervision)',
    expected_independence_from_MoGe2_FG='n/a', access_gating='none', recommended_pilot='B (optional; support-plane / floor mask for camera-height and extent-above-floor cues)', evidence='HF API; local import test')
add(id='S7', tier='low', category='detector / captioner', name='Florence-2-large', official_repo='transformers Florence2 (microsoft/Florence-2-large)', checkpoint_source='HF microsoft/Florence-2-large (1,554 MB)', paper='arXiv 2311.06242', paper_date='2023-11', public_release_evidence='HF created 2024-06-15',
    license_code='mit', license_weights='mit (HF card)', params='777 M', download_size='1.55 GB', py39_env_status='Florence2ForConditionalGeneration imports (V); the Hub repo uses custom remote code (not audited)', cpu_mps_status='not verified', linux_cuda_status='yes',
    intermediate_features='boxes/captions', required_preprocessing='task prompts', needs_known_intrinsics='no', single_rgb_only='yes', eng_complexity_1to5='2', training_exposure_AV2_ARKit_SUN_TUM='n/a', expected_independence_from_MoGe2_FG='n/a', access_gating='none',
    recommended_pilot='no (GroundingDINO/Qwen3-VL cover it)', evidence='HF API; local import test')

# ---------------------------------------------------------------- D. human-body metric cues
add(id='H1', tier='low-coverage', category='human mesh recovery (metric body size)', name='SAM 3D Body (DINOv3-H+ / ViT-H)', official_repo='github.com/facebookresearch/sam-3d-body', checkpoint_source='HF facebook/sam-3d-body-dinov3 (model.ckpt 2,109 MB + mhr_model.pt 696 MB; gated: manual)',
    paper='not verified', paper_date='released 2025-11-19 (README)', public_release_evidence='repo created 2025-07-29; HF 2025-11-17', license_code='SAM License', license_weights='SAM License (gated manual approval)', params='840 M (DINOv3-H+, README)', download_size='~2.8 GB',
    py39_env_status='not verified (INSTALL.md not read)', cpu_mps_status='not verified', linux_cuda_status='yes', intermediate_features='3-D body mesh (MHR), keypoints', required_preprocessing='person box/mask prompts', needs_known_intrinsics='not verified', single_rgb_only='yes',
    eng_complexity_1to5='4', training_exposure_AV2_ARKit_SUN_TUM='not verified', expected_independence_from_MoGe2_FG='high but coverage-limited (people are rare in ARKit/SUN/TUM frames; small in AV2)', access_gating='manual approval on HF (owner action)',
    recommended_pilot='no (use person height as one entry of the closed-vocabulary size table in pilot B)', evidence='GitHub API; README; HF API')
add(id='H2', tier='excluded', category='human mesh recovery', name='CameraHMR', official_repo='github.com/pixelite1201/CameraHMR', checkpoint_source='not verified', paper='3DV 2025 (not re-verified)', paper_date='2024-12 (repo created 2024-12-09)', public_release_evidence='GitHub API; last push 2025-11-21',
    license_code='none detected (GitHub API license=null; LICENSE.md not found)', license_weights='not verified (body-model licences usually non-commercial)', params='not verified', download_size='not verified', py39_env_status='not verified', cpu_mps_status='not verified', linux_cuda_status='not verified',
    intermediate_features='body mesh + camera FoV', required_preprocessing='-', needs_known_intrinsics='no (predicts FoV)', single_rgb_only='yes', eng_complexity_1to5='4', training_exposure_AV2_ARKit_SUN_TUM='not verified', expected_independence_from_MoGe2_FG='coverage-limited',
    access_gating='licence unclear', recommended_pilot='no', evidence='GitHub API')
add(id='H3', tier='excluded', category='generative-painting metric scale', name='Metric from Human (MfH)', official_repo='github.com/Skaldak/MfH (mirrored at yizhou42/MfH)', checkpoint_source='Depth Anything ViT-L + SD-2 inpainting + 4D-Humans (auto-download)', paper='NeurIPS 2024', paper_date='2024-12', public_release_evidence='README (tested: Ubuntu 22.04, CUDA 11.8, 1x A100 80G)',
    license_code='LICENSE.md present (not read)', license_weights='composite', params='several models', download_size='large (SD inpainting + HMR)', py39_env_status='conda environment.yml', cpu_mps_status='A100 tested only', linux_cuda_status='yes (A100)', intermediate_features='-', required_preprocessing='-', needs_known_intrinsics='yes (K is an input per paper)',
    single_rgb_only='needs K', eng_complexity_1to5='5', training_exposure_AV2_ARKit_SUN_TUM='n/a', expected_independence_from_MoGe2_FG='high but unproven on these domains', access_gating='none', recommended_pilot='no (generative test-time adaptation per image; compute and K requirement)', evidence='arXiv-mirror text, GitHub README')

# ---------------------------------------------------------------- E. published systems whose idea (not code) is reused
add(id='P1', tier='design-reference', category='size-prior scale recovery (system)', name='MAGE "accidental rulers"', official_repo='project page guangzhaohe.com/mage: the "Code" link is a placeholder (href="#"); no repository found by GitHub search', checkpoint_source='none',
    paper='arXiv 2612.17342', paper_date='2026-12-10', public_release_evidence='arXiv listing 2026-12-10; project page fetched 2026-12-17', license_code='none (no code)', license_weights='none', params='uses a proprietary VLM agent with web/reverse-image search + SAM 3 + a custom geometry pipeline',
    download_size='n/a', py39_env_status='n/a', cpu_mps_status='n/a', linux_cuda_status='n/a', intermediate_features='-', required_preprocessing='-', needs_known_intrinsics='estimates intrinsics with its own pipeline', single_rgb_only='yes (single frame or video)', eng_complexity_1to5='not runnable',
    training_exposure_AV2_ARKit_SUN_TUM='n/a (training-free)', expected_independence_from_MoGe2_FG='high (external size knowledge)', access_gating='no code', recommended_pilot='design reference for B (robust log-size posterior, RANSAC, endpoint verification); authors report a KITTI failure where three signs share the same wrong retrieved size and RANSAC keeps them', evidence='arXiv text; project page; GitHub search')
add(id='P2', tier='design-reference', category='size-prior scale recovery (system)', name='UniMetric', official_repo='github.com/yanglei18/UniMetric', checkpoint_source='no own checkpoint; uses 9 geometry models + SAM 2 + a VLM (Seed1.8 via API); 51,339 precomputed VLM responses for MetricBench only', paper='arXiv 2610.16945', paper_date='2026-10-12',
    public_release_evidence='repo created 2026-10-08', license_code='"code licence pending confirmation" (README)', license_weights='composite', params='-', download_size='MetricBench 50.2 GB + 7.1 GB archives', py39_env_status='Python 3.11 conda env', cpu_mps_status='README requires Linux x86_64 + CUDA GPU', linux_cuda_status='yes',
    intermediate_features='-', required_preprocessing='-', needs_known_intrinsics='no', single_rgb_only='sequence-oriented but per-frame object anchors', eng_complexity_1to5='not runnable here; the convex interval estimator is a ~50-line re-implementation',
    training_exposure_AV2_ARKit_SUN_TUM='n/a', expected_independence_from_MoGe2_FG='high', access_gating='API credentials for new VLM calls', recommended_pilot='design reference for B (interval likelihood, support-plane height measurement, category reliability weights). Controlled K=1 scale error 4.5-7.2 % with exact relative heights (paper Table 1)', evidence='arXiv text; README')

# ---------------------------------------------------------------- F. encoder-probe controls
add(id='E1', tier='control-only', category='frozen visual encoder (no metric supervision)', name='DINOv3 ViT-L/16 (LVD-1689M)', official_repo='github.com/facebookresearch/dinov3', checkpoint_source='HF facebook/dinov3-vitl16-pretrain-lvd1689m (1,213 MB; gated: manual)', paper='arXiv 2508.10104', paper_date='2025-08',
    public_release_evidence='repo created 2025-08-07; HF 2025-08-06', license_code='DINOv3 licence (GitHub API: NOASSERTION)', license_weights='other (gated manual)', params='303 M', download_size='1.21 GB', py39_env_status='transformers 4.57.6 has a dinov3_vit module (class name not verified)', cpu_mps_status='not verified',
    linux_cuda_status='yes', intermediate_features='patch tokens, CLS', required_preprocessing='standard', needs_known_intrinsics='no', single_rgb_only='yes', eng_complexity_1to5='1', training_exposure_AV2_ARKit_SUN_TUM='web images; no metric labels',
    expected_independence_from_MoGe2_FG='tokens are a stronger relative of the DINOv2 tokens inside MoGe/FG; expected to add recognition, not metric evidence', access_gating='manual approval on HF (owner action)', recommended_pilot='no (token-probe control only; do not fund)', evidence='GitHub API; HF API')

with OUT.open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=COLS)
    w.writeheader()
    w.writerows(R)
print('wrote', OUT, len(R), 'rows')
