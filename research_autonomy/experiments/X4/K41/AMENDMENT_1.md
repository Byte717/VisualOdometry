**Lead, 2026-12-23:** accepted, with both easings named. Filed before K2 was scored.

**AMENDMENT 1 to K41. Replaces points 1 to 4 of X4.4 and step D1. No model number may be read.**

- **Objects.** K2's rule as built (`x1_size.test`), all 16 words, replaces "60% of the outline is a real depth edge" (**easier**: sensor depth has holes exactly there). Depth is read only in the shrunken mask. A second copy must fit in the object's own photo by the placing rules, at least 7 px from the original (stricter). One object seen in two frames of a place counts once.
- **Search.** K2's detector runs once over the training frames not yet searched in ARKitScenes, Hypersim and PanoInfinigen.
- **Placing** replaces "contact within 5%, then 8%" (stricter). Foot point on level measured floor at depth Z_T. Resize by (f_host/f_donor)(Z_A/Z_T), never enlarge. New depth Z_A(u)+Z_T−Z_A: no contact gap is left. |ln(Z_T/Z_A)| ≤ .2; viewing row within 4°; floor normals within 10°; object fully inside, at least 10% of picture height, K2's visibility limit. Host depth known on 50% of the covered pixels; at most 1% of these over 3% nearer than the object. Above the object's lowest 20%, the covered host is at least .15 (ln, median) farther. No colour change.
- **Pairs.** Real donors (ARKitScenes, MetricScenes) only into real hosts, rendered into rendered. Never the same place.
- **Hosts.** Training sites, C1 filter, K1's hash order, families in turn, one host a site (TartanAir two), at most 120 a family. One object each, then a second from another donor place where it fits. At most 3 uses an object. Every pixel set of K1b needs 30 known samples.
- **PASS:** at least 240 hosts, and at least 40 in each of 3 families, PanoInfinigen among them. One object is enough (**easier** than two donors: the number of hosts carries the power).
- **Else STOP:** X4.4 and X1.1 end, reason "no supply".
- **Print:** refusals by family; floor depth and viewing row of hosts with and without an object; picture share of up to six objects in one host.

PASS shows only that valid places exist in photos with a visible level floor. STOP does not test the idea.

## Judge's note

**Build: yes.** It is a count on CPU plus one detector run (about 2,500 frames at K2's .45 s = .31 h, not the attacker's .6).

**Checked by me** (from K2's pair lists and the code):
- 89 of 256 pairs mix real and rendered photos.
- K2's placement rates average 43%, so the 60% mark passes in under 1% of draws. If two donors are a quarter harder to find, the 30% stop fires in about 34%.
- Six objects reach 10% of the picture in 38% of draws.
- The label gap at the contact follows from the rule itself.

**Not checked:** the outline counts (0 of 21 ARKitScenes objects) and the counts of room for a second copy. They are on the cluster, and the login is closed. The rule change does not rest on them: the test needs a clean cut and a depth step in the host, not a depth edge around the donor object.

**Changed against the attacker:**
1. **One object a host is enough.** Two objects bring little: by formula, power for Q1 at a true added spread of .12 falls only from .47 to about .40. Asking for two donors needs 480 placements, but today's rendered objects allow at most 447, and it favours hosts with large floors.
2. **The extra search always runs.** Today's 12 real objects with room for a copy allow at most 36 ARKitScenes placements, below the 40 needed.
3. **PanoInfinigen must be among the families,** because MoGe-2 trained on ARKitScenes and Hypersim and probably on TartanAir.

**Special hosts:** choosing hosts by supply cannot create an effect, because each host is its own control. It does limit the result to photos with a visible level floor.

**Outlook:** MetricScenes will not count as a family (16 pairs from 1,634 photos). ARKitScenes is open: its 913 unsearched frames come from the same 381 rooms, all probably searched once already. TartanAir has only 46 sites and may miss 40 hosts. I put the chance of a K41 pass near one in two; that is a judgement, not a calculation.
