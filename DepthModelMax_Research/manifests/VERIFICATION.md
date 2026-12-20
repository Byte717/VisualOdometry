# Verification record

The complete A1 export was copied using resumable rsync. Its 17 recorded artifact entries, including weights, match the publisher directory manifest. The copied clean-process verification receipt reports successful depth and mask parity from the original Lambda export. A1’s original best, latest and previous checkpoint sidecars and the pinned unmodified ViT-B registry hash match the local files. The legacy selected best has weights and its validation provenance. The latest and previous have eight AdamW state entries and six RNG fields, including CUDA and augmentation generator states. [Checkpoint state inspection](a1_checkpoint_state.json)

The full V5 continuation directory was copied using resumable rsync and passed all 3,154 published SHA-256 file checks. The raw Lambda evidence list passed 6,294 independent remote-to-local checks. Hashes and transfer logs are in this directory. The wider inventory includes separately retrieved material and generated research outputs. Its two manifest files are excluded from their own records.

The cloud launcher was checked in dry-run mode. The original export was validated by its checksum and its existing clean-process receipt. No new model inference or training was run during this closeout. The cloud continuation and environment install have yet to be exercised on the future rented Linux CUDA runtime.

The original Lambda artifacts were preserved. The research copy contains model weights, metrics, fingerprints and predictions. Original qualitative RGB and ground truth arrays are outside the research package. Local package checks can be repeated with:

```bash
cd /path/to/DepthModelMax_Research
sha256sum -c manifests/SHA256SUMS
```
