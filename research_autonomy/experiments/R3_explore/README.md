# Round 3 exploration: cheap tests on exposed data
51 ideas: 33 from ten independent agents (`ideas_agents.json`), 18 from the prompt driver (`../../context/driver/R3_ideas_driver.md`). Written before Gate 1 and Block D were scored.

**Rules, fixed 2026-12-23 before any test ran**
1. Exposed data only, and only through `lib.py`. Nothing fresh, reserved or locked.
2. Tune on the `dev` half of scenes. Freeze the method in `PLAN.md`. Score the `judge` half once per idea; `judge_log.jsonl` records each look.
3. Kill thresholds are the ones written with the idea. If the available data cannot run the test as written, the change goes in `PLAN.md` before the judge half is scored.
4. Every test, passed or killed, is checked by a second agent for errors and leakage. Survivors get a separate novelty check.
5. Both halves are exposed and were used in earlier rounds. **A pass is a ticket to a registered test, not a result.** With this many ideas, about one in twenty nulls clears a 95% interval by luck, so the number of ideas tried is reported next to every pass.

| Test | Ideas | Data |
|---|---|---|
| capacity | shared-bias-1, error-model-1, other-fields-3 | published results |
| deshrink | error-model-2, contrarian-1, weak-supervision-3, driver-16 | published results, pack |
| observability | camera-2, driver-11 | pack |
| focal-gain | camera-3, driver-5, architecture-3 | pack, published |
| same-camera | camera-1 (test A only), contrarian-3 (framing only) | pack |
| relief | architecture-1 (offline part) | pack |
| local-weights | error-model-4 | published, pack |
| intervals | error-model-3 | published, pack |
| rangefinder | distillation-1 (step 1), weak-supervision-1 (step 1) | pack, simulated readings |
| privileged-focal | distillation-2 (offline part) | pack |
| shift-crossing | test-time-1 | pack |
| shape-only | physics-1 (step 0) | pack |
| right-angle | physics-2 | pack |
| levelling | other-fields-4 | pack |
| per-pixel-size | driver-6, driver-15 | pack |

Need a GPU, so not in this batch: shared-bias-2, shared-bias-3, error-model-5, architecture-2, test-time-2, test-time-3, camera-1 (test B), driver-3, 9, 10, 12, 13. Need training or new data: distillation-3, weak-supervision-2, physics-3, other-fields-1 and 2, contrarian-2, driver-1, 2, 4, 7, 8, 14, 17, 18.

## GPU batch (registered 2026-12-23 while the sweep was running, before any analysis; only the first image's records were seen, as a smoke test)
`code/sweep.py`: 400 exposed images (ETH3D 10 per scene, ARKit 10 per room, Argoverse 5 per drive), five models, up to 24 presentations each. `code/normals.py`: MoGe-2 normal-head output for the same images. Same dev and judge halves, same single look.

| Idea | Data in the sweep | Kill rule |
|---|---|---|
| shared-bias-3 (pipeline look) | 8 pipeline variants | as written with the idea |
| error-model-5 (token dose) | tok600, 1200, 2400; MoGe-type models | as written; the patch-dropping check is not run |
| test-time-3 (vertical framing) | keep_top, keep_bottom, keep_left, keep_right, true focal | as written; run for all five models |
| driver-9 (zoom choice) | base, zoom1.25, 1.5, 2 | as written, with 4 zooms instead of 7 |
| driver-10 (framing average) | cut_top, cut_bottom, cut_left, cut_right, hflip | ensemble gain under 3% |
| driver-12 (stability weights) | spread over all no-focal variants | as written |
| architecture-2 (normal head) | normals output | as written |

Masking is not varied, so the masking half of driver-10 stays untested.
