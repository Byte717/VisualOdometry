**Lead, 2026-12-23:** accepted: not built.

**AMENDMENT 1 to K11b, before any code or score. K11b is withdrawn and not built.** It gives no PASS, no KILL and no number. It counts as dropped on paper, not as tested. Nothing gets easier to pass.

- **Reason 1: comparing the GPS track with the laser track passes by construction.** The drives are long: 2,474 km in all 371 car drives, 6.7 km on average. By hand, noise that fades over 100 s gives a scale error of about .001 at 3 m, .003 at 10 m and .009 at 30 m on a straight average drive, and twice that if the drive is folded to half its extent. The pass mark is .04. So even 30 m of noise would pass, while K11 expects labels with 10 m of noise to fail.
- **Reason 2: the other reading, metres from reconstructed photos, cannot be run.** We hold 8 frames per drive, several hundred metres apart. It would need new videos. It would also test a forward-looking car camera at about 12 m/s on average, and K11 excludes tracks at 7 m/s or more.
- **Reason 3: K11 already answers the useful part.** Its P2 reads the label error on the real tracks, with their real GPS noise, so no noise has to be assumed. Its self test checks the scale fit on made-up tracks.
- **What a PASS or KILL would have shown:** a PASS nothing about street walks, a KILL nothing about X2.2.
- **What rules now:** K11 with its amendments decides X2.2 alone. In the queue, "K11, K11b" becomes "K11". Nothing from OctoSense counts for or against X2.2.
- **Limit that stays open:** P2 compares two halves of one reconstruction. An error common to both halves is not seen. K11b would not have shown it either.
- **For any later use:** OctoSense's `fused_traj` contains GPS, so it is never "laser" truth for a GPS test. Only the laser-inertial track (`ouster/odom`) is free of it.

## Judge's note

Do not build. I accept the attacker's withdrawal.

**Checked**
- The long-drive argument holds by hand calculation with the totals in the dataset card (2,474 km, 59 hours, 371 car drives).
- The card says `fused_traj` is GPS fused with laser odometry, and that 239 of the 371 car drives have only plain GPS (about .5 to 3 m).
- K11's amendment excludes tracks at 7 m/s or more.

**One correction to the attacker:** K11's self test uses 3 m noise only. The line that 10 m noise fails (1% pass) is K11's expected result for its marks, not its self test. The conclusion does not change.

**Phone GPS noise:** 3 m is kind. K11's own numbers already show the cost: good labels pass in 99% of draws at 3 m and 46% at 5 m. K11 reads real tracks, so its verdict does not depend on that guess.

**Not checked, because the iLab login closed:** his counts for the Philadelphia drives (222 drives, 105 places, 155 with plain GPS, median 648 m between frames) and his 98% figure at 30 m. The box does not rest on them.
