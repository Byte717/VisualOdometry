# DepthModelMax research closeout

V4 A1 is the lead research candidate. Against its own MoGe-2 ViT-B initialization, A1 lowered metric AbsRel on the saved KITTI archive by 32.7%, with a 95% paired interval of 28.8% to 36.2% lower. The conclusion survives exclusion of the KITTI drive whose synthetic clone appeared in A1 training. A1 preserved scale-aligned shape and ran in roughly 42 ms on an RTX 3090. Its raw error increased substantially on ETH3D. The V5 follow-up preserved relative geometry but worsened KITTI metric accuracy by 30.5% versus its pretrained ViT-L.

## Contents

| Path | Contents |
|---|---|
| `models/v4_a1/export/` | Complete original verified A1 export including the model, inference loader, calibration implementation and verification receipt |
| `models/v4_a1/training/ckpt/` | Original best, latest and previous checkpoints and their checksum sidecars |
| `models/v4_a1/pretrained/` | Pinned unmodified MoGe-2 ViT-B checkpoint |
| `models/v5_continuation/` | Verified portable V5 decoder, calibration-only and pretrained reference package with available optimizer states |
| `benchmarks/raw/` | Saved Lambda numeric records, per-image receipts, recovery logs and historical paper artifacts |
| `benchmarks/consolidated/` | Protocol-labeled accuracy, inference, paired uncertainty, coverage, failures and compute tables |
| `paper/` | Scientific interpretation, figures and the data used to produce them |
| `cloud/` | Preserved training source, environment pins, portable launchers, historical archive manifests and dormant future controls |
| `manifests/` | Transfer and checkpoint verification, content inventory, provenance and overlap evidence |

The original run artifacts remain on Lambda. The local package includes no raw benchmark archives or redistributed training caches. Source RGB and GT arrays were excluded from the portable qualitative archives. The package contains model-derived depth predictions and saved research illustrations.

## Start here

- [Scientific findings](paper/analysis/FINDINGS.md)
- [Evaluation protocols and missing comparisons](paper/analysis/PROTOCOLS.md)
- [Cloud deployment, inference and continuation commands](cloud/README.md)
- [Prepared A1 controls and publication requirements](paper/analysis/NEXT_EXPERIMENTS.md)
- [File inventory and provenance](manifests/inventory.csv)
- [Transfer verification](manifests/VERIFICATION.md)

Keep the full directory on private storage. The ignore rules exclude model and raw-evidence trees from Git. Use `manifests/SHA256SUMS` from this directory to check the local research content after copying it to another server. The V5 subdirectory also retains its independently verified Lambda package manifest.
