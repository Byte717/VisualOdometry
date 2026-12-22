# Reserved outdoor confirmation: measured urban perspective crops

The [ZüriPano raw enrollment](../experiments/E022/enrollment.json) froze one panorama per publisher location before any raster access. All 11 selected scans were decoded successfully. Use the [E023 combined input manifest](../experiments/E023/inputs.json) for later inference, with the following location consolidation based on published geography and no model scores.

| Group for paired uncertainty | Selected source locations | Role |
|---|---|---|
| Albisrieden | Albisrieden, Freilagerstrasse | Audit/excluded |
| Zürich north (Seebach/Opfikon) | Arianestrasse, Velopalast, Opfikon | Confirmation |
| Oerlikon | Baumackerstrasse, Franklinstrasse, Gubelstrasse, MFOPark | Confirmation |
| Hönggerberg | Hönggerberg 1, Hönggerberg 2 | Confirmation |

Freilager is [in Albisrieden](https://freilager-zuerich.ch/quartier); keep it out of scoring together with the predeclared audit site. The [city naming notice](https://www.stadt-zuerich.ch/misc/de/mitteilungsarchiv/medienmitteilungen/2011/11/111130c.html) places Arianestrasse at [the Velopalast address](https://velopalast.ch/de/Kontakt); combine these and nearby Opfikon conservatively. The federal [Oerlikon inventory](https://api.isos.bak.admin.ch/ob/5800/doc/ISOS_5800_Oerlikon.pdf) and [city MFO-Park page](https://www.stadt-zuerich.ch/de/stadtleben/sport-und-erholung/park-und-gruenanlagen/mfo-park.html) underpin the Oerlikon grouping. Both Hönggerberg sections belong to one [ETH campus](https://ethz.ch/en/campus.html). Exact scanner distances and shared fields of view remain unknown. Report 9 source panoramas, 36 RGB crops, and 3 coarse spatial groups rather than treating 36 views as independent. Coarse paired uncertainty is descriptive.

Compare a separately frozen candidate, untouched MoGe-2 ViT-L, and ordinary R158 with common RGB, axial metres, unknown intrinsics at 1,728 tokens. Every yaw is an independent RGB-only input, with per-location and grouped aggregation after scoring. Report raw and scale-aligned AbsRel, RMSE, long-range ratios and coverage. The publisher's mask excludes specular returns and a band around measured depth jumps; boundary metrics are unavailable, and normals are conditional diagnostics on valid smooth support only. The evaluation does not establish outdoor coverage beyond this single city or independence from unknown upstream pretraining. The final cohorts remain separate and unopened.
