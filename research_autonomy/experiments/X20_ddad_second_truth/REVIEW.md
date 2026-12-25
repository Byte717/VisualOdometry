# What the review found and what changed (X20 and X21)
2026-12-24. Four agents read the rules and programs apart from each other, before the freeze and before any data. All four said: freeze after the must-fix points. No real photo or depth had been opened.

**X20, faults that would have given a wrong answer or word**
- **Dirt or car body in the photo** (reader a): points that stand still in the photo pull the found turn to zero. On a made-up street d was wrong by up to -.04, and gates 2 and 4 passed. Now pairs that move less than 1 pixel are left out.
- **Gate 5 would have failed a perfect method** (a, b, d): expected and measured change were different quantities (slope 1.3 to 2 in one test, .58 in another), and the expected value depended on the spacing of the laser rows. Now both sides are the same weighted median on the same pixels.
- **One row off** (a): the cut at the top of the filed photo could be one row wrong. Now the best of three rows by the photo itself.
- **A truck alongside** (a): one photo can be wrong by a factor of 3, and no gate sees it. Now the scene value is the median of its photos.
- **A wrong pose still scored** (a). Now neighbours that contradict the pose file are dropped, and gate 2 is tighter (.2 degrees).
- **Camera or car places** (a, d): the rule was in no program. Now decided once, from the pose file alone (`choose.py`).
- **The full run could never get a word** (b, d): the count always asked for 8 scenes. Fixed.
- **"Truth error matters"** blamed the laser although motion errors alone can give it (b, d). New words.
- **The planted distance error proves nothing** (a, b, d): it comes back by algebra. No longer a gate.
- **Missing photos, missing scenes, one scene carrying a gate, standing cars** (b, d): all now counted, listed or replaced by a fixed rule.
- **The choice of scenes was in no program** (d). Now `choose.py`, frozen.

**X21**
- **"Method works" could be printed with b wrong by .015 to .028** when furniture had moved by 2 cm (c). New gate 5: the fit without each quarter of the room.
- **The limit .038 was not half** (c, d). Now .0375.
- **Input mistakes were reported as "method does not work"** (c, d). Now "files not understood; nothing measured".
- **A run-away answer looked perfect** (c). New gate 2.
- **The halves were helped by the common start** (d). Now each half starts from the makers' places.
- **The bend may not be carried over to NYUv2 without an assumption** (d). It is now in the sentence itself.

**Own change after the test runs:** a pixel takes its depth from the farthest neighbour that accepted it, not from the median of the neighbours. With 3 cm of random error in the car's places, single photos were off by up to .037 because of the 1.5 m neighbour.

**Second own change after the test runs, gate 5 again.** Two versions failed on made-up streets where the main value d was right to .0006:
- Medians of the change (as repaired after the review): slope .95 with a perfect laser, .81 with 3% noise per laser point. The median of a mixture of changed and unchanged pixels moves with the noise.
- Plain means of the change: slope .80 with and without noise. A few pixels at the edges of things rule the mean.

Now a line through 0 with the least absolute misses, per half photo. Test with 1 cm laser noise (32 made-up photos): slopes .92 to 1.02 in all but one half photo (.79, where the shift changes almost nothing), scenes .94 to .99. In the two photos with a truck alongside, whose depths are truly wrong, the slope is near 0. So the gate can also fail.

**Second reading, by a fifth agent, of the changed parts** (verdict: freeze after two must-fix points):
- A rough laser lowers the slope of gate 5, and the method would have been blamed. Now "gate 5 cannot be judged: the laser is too rough", with a limit fixed from the agent's test.
- Photos that failed gate 1 were still counted. Now they are not usable.
- Smaller: the depth file's field `unit` is now read; no slope at all has its own word; the noise between halves is a median like the scene value; rows, order of the tests and limits of gate 5 are now in the text; three checks added to `scenes.py`.

**Own change:** `run.py` can be started again and measures only what is missing, because test processes on the shared machine were stopped from outside without a message.

**Not taken over:** doubling the shift of gate 5 when it changes too little (the word is then "cannot be judged"); fewer than 20% room in the stretch gate (the team lead approved 20%).
