# E01, real camera data from the photo file: literature check, 2026-12-23

**Answer in five lines**
1. **It depends on how the photo arrives.** Reported shares of photos with any camera data: 86% straight from a phone, 72 to 74% of photos sent to a print shop (68% with a focal length), 40 to 42% on the open web, none after a chat app's normal photo mode. So for web and chat photos E01 already falls below the file's own mark of 0.5; for original files it probably passes (estimated).
2. **How often it is wrong:** 7 to 32% of phone photos are digitally zoomed (reported). iPhones store the zoomed lens, Pixels the unzoomed one. For later crops I found no measured share. Ordinary tag error is small: median 3.1 to 3.5% on two old photo collections, with rare large outliers.
3. **Why the true lens can hurt:** on a few sets it moves nearly all photos too far by a similar amount, with no clear change in the scatter between photos. Without the lens that shift is smaller or hidden. A 2026 paper reports this on HAMMER; our stored K53 numbers show it on HAMMER and RELLIS-3D.
4. **What causes that shift is not known.** Our narrow-lens test was a clear negative, so RELLIS-3D stays unexplained. I found no paper that tests the true lens on RELLIS-3D.
5. **Advice: keep E01 as an optional input for original files, not as a method.** "Gated per family" needs true depth of that family, so it cannot be switched for one unknown photo.

"Full text" = main text read as arXiv HTML or PDF text. Numbers are reported in the paper named, unless "computed" (my arithmetic on them), "estimated" or "measured here" is written.
|bias| = size of a set's mean signed error in ln(depth). "True lens" = the focal length supplied with the data set.

## 1. How often is there camera data?
| Claim | Source, place | Protocol | Status |
|---|---|---|---|
| 86.4% of fresh phone photos | [Xu et al., RAID 2015](https://www.eecis.udel.edu/%7Ehnw/paper/raid15.pdf), Sec. 3, Fig. 1. Full text | 612 crowd workers, one photo each, sent by e-mail. "Has data" = maker or model filled in; focal length not counted | CONFIRMED |
| 76.4% and 94.1% of originals on Flickr | same, Sec. 4, Fig. 3 | 18,404 photos of a smartphone group; 43,704 uploads of late 2014, 94% from cameras | CONFIRMED |
| 41.5% and 40.4% on the open web | same, Sec. 5, Fig. 5 | 38,140 from Google Images; 97,403 from 611 top sites | CONFIRMED |
| 72.0% at a print shop, 2007 | [Wueller and Fageth, SPIE 2008](https://doi.org/10.1117/12.766702), Sec. 2.1, 2.2. Full text (archived copy) | 4,788,645 customer photos. 94.5% of those with data also have a focal tag: 3,256,955 = **68.0% of all** (computed) | CONFIRMED |
| 74% at the same shop, 2017 | [same authors, EI 2018](https://library.imaging.org/ei/articles/30/5/art00011), p. 1. Full text | 11 million photos, 30% from phones. No focal share given. The authors say that editing or shrinking can delete the data | CONFIRMED |
| Chat photo mode removes it, document mode keeps it | [Soni 2025](https://www.sciepublish.com/article/pii/567), Table 2. Full page | WhatsApp, Telegram, Signal; also lost in Instagram, Messenger, Snapchat. 12 phones listed, but only "10 images" named as the data. No app versions; focal tag not among the six fields | CONFIRMED for maker and model, NOT CONFIRMED for focal |
| 7 of 10 platforms delete camera data | [Giudice et al. 2016, arXiv 1610.06347](https://arxiv.org/abs/1610.06347), Table III. Full text, table seen as image | Facebook, Flickr, Imgur, Twitter, WhatsApp, Instagram, Telegram delete; Google+, Tumblr, Tinypic keep | CONFIRMED, old |
| Flickr, Google Photos, Drive, Dropbox, OneDrive pass the original through | [IPTC test 2019](https://iptc.org/news/social-media-sites-photo-metadata-test-results/). Full page | Upload, then "save as" or download. Facebook, Twitter, Unsplash, Pexels, Pixabay strip it. Focal tag not named | CONFIRMED |
| Focal tag common in Flickr files with data | [EXIF as Language, arXiv 2301.04647](https://arxiv.org/abs/2301.04647), Sec. 4, Table 9. Full text | Focal length and digital zoom ratio are 2 of 44 tags present in over half of 1.5M photos; photos with under 10 of the tags were dropped first | CONFIRMED, no exact share |

## 2. How often is it wrong?
| Claim | Source, place | Protocol | Status |
|---|---|---|---|
| 7 to 32% of phone photos are zoomed | [Zoom Breaks Metric Depth, arXiv 2612.32398](https://arxiv.org/abs/2612.32398) v1, Sec. 4.7. Full text; its supplement is not in the HTML | 5,000 photos, 12 phone models, Wikimedia Commons. iPhone 9 to 32%, Pixel 7 to 16%; median zoom 1.6 to 4.3. Chosen uploads, not random use | CONFIRMED |
| Phones disagree on the tag | same | Zoomed lens written by iPhones in 602 of 603 zoomed photos; unzoomed by Pixels in 129 of 130; Samsung either way (22 of 35) | CONFIRMED |
| Common loaders miss this | [Depth Pro `utils.py`](https://github.com/apple/ml-depth-pro/blob/main/src/depth_pro/utils.py), [COLMAP `bitmap.cc`](https://github.com/colmap/colmap/blob/main/src/colmap/sensor/bitmap.cc), read today | Both use the 35 mm tag. Neither reads DigitalZoomRatio | CONFIRMED |
| A crop makes the lens too short by exactly the crop factor | same code: focal in pixels = tag x image diagonal / 43.27 | A 1.5x crop with the tag kept gives an error of .405 in ln (computed) | CONFIRMED by arithmetic |
| Tag against 3D reconstruction | [Snavely, PhD thesis 2008](https://grail.cs.washington.edu/wp-content/uploads/2015/10/SnavelyPhd.pdf), Fig. 3.7. Relevant sections read | Trevi: median 3.5%, mean 12%. Hagia Sophia: median 3.1%, mean 7.8%. The means are driven by outliers | CONFIRMED |
| About 1% of web JPEGs show an original preview that no longer matches | [Murdoch and Dornseif, 21C3 2004](https://events.ccc.de/congress/2004/fahrplan/event/271.en.html), [slides](https://www.cl.cam.ac.uk/~sjm217/talks/ccc04_hiddendata.pdf) p. 47 | 372,105 files; 18.7% had a preview; software flagged 9.3% of those, before false alarms were removed. Many were crops. Only a floor for crops | CONFIRMED, very old |
| Half of Flickr uploads carry an edit history | Xu et al., Fig. 3 and 5 | 50.2% (12.3% in the phone group); 25.4% and 14.1% on the web. An edit is not always a crop | CONFIRMED |
| Meaning of the fields | [Exif 2.31, CIPA DC-008-2016](https://people.cs.umass.edu/~liberato/courses/2017-spring-compsci365/files/DC-008-Translation-2016-E.pdf) (university copy), p. 69 to 70 of the PDF | 35 mm tag: whole number, 0 = unknown, no formula given. Zoom ratio 0 = not used. Neither text says whether the 35 mm value includes zoom | CONFIRMED |

Computed: rounding to whole mm costs up to 2% at 24 mm and 4% at 13 mm; reading the tag by width instead of diagonal changes a 4:3 photo by 4%.
**An outdated lens is the worst setting that paper tested:** with the lens of the uncropped photo, MoGe-2's AbsRel at 2x zoom is .425 (2612.32398, Sec. 4.4: 60 NYUv2 scenes, raw). Without a camera it is about .10 on the standard copy of NYUv2, but nearly doubles on the copy used for this test, so the gap is not a matched one.

## 3. Why does the true lens make some models worse?
| Claim | Source, place | Protocol | Status |
|---|---|---|---|
| It helps on average | [What the Averages Hide, arXiv 2611.20518](https://arxiv.org/abs/2611.20518) v2, Sec. 7, Tables H.1 to H.7. Full text | 8 models, 7 sets, raw metres. Mean share of pixels within 1.25 rises for all 8, by .018 to .135 | CONFIRMED |
| It hurts mainly on HAMMER | same | That share falls in 5 of 56 model-set pairs: 4 on HAMMER, 1 on NYUv2 (computed) | CONFIRMED |
| It removes scatter but can expose a shift | same | Scatter of the size error falls in 53 of 56 pairs; \|bias\| grows in 17 (computed). MoGe-2 on HAMMER: bias +.005 without, +.199 with; scatter .322 to .300 | CONFIRMED |
| The shift is not a fault of one lens method | same, Table H.7 | Models that cannot run without the true lens are also too far on HAMMER: Metric3D v2 +.28, DA3 +.22, DepthVLM +.68; MetricAnything's depth model is -.14 | CONFIRMED |
| MoGe-type models: the size output never sees the lens | same, Appendix B | The lens changes only a shift along the view axis, fitted afterwards | CONFIRMED |
| UniDepthV2-L: lens right, depth still wrong | 2612.32398, Table 1, Sec. 4.4 | NYUv2, 2x zoom: AbsRel .157 with its own lens, .159 with the true one. Depth Pro: .273 to .134 | CONFIRMED |
| The result depends on the metric | [Depth Pro 2, arXiv 2611.26603](https://arxiv.org/abs/2611.26603) v1, Tables 2 and 8. Tables and method read | 10 models, 11 sets. True lens worse in 27 of 110 pairs by pixels within 1.25, in 50 of 110 by AbsRel (computed). MoGe-2: 1 and 8 of 11, Booster and HAMMER among the 8 | CONFIRMED |
| True lens hurts distances between points | [Pumpire, arXiv 2610.12423](https://arxiv.org/abs/2610.12423) v1, Table 9. Relevant sections read | Worse in 47 of 56. But the lens is only used to unproject; depth was predicted without it. Not our case | CONFIRMED, limited use |
| Cause: lenses rare in training | [FoundationGeo, arXiv 2607.11588](https://arxiv.org/abs/2607.11588) v3, Sec. 3.3, Fig. 4 | Overlap of lenses and accuracy go together over seven sets; varied lenses beat one lens in a rendered test. 2611.20518 (Appendix K) disagrees for models given the true lens: they fail on the same photos | NOT CONFIRMED as the cause |
| UniDepth gains 7.7 to 11.1 points from the true camera | [UniDepth, arXiv 2403.18913](https://arxiv.org/abs/2403.18913) v1, Tables 5 and 9 | Unseen sets; 57.06 to 68.11 and 64.45 to 72.17. Camera given in training **and** test, so not a test-time gain | CONFIRMED, but the ideas file reads it too generously |

**Our own records, measured here, all exposed photos.** K53: `results/x10/K53/score.txt`; raw, four-model average, mean size error. "Shift removed" subtracts each set's own mean error, so it uses true depth: a diagnostic, not a method.
| Set | No camera | True lens | Change | Change with the shift removed |
|---|---:|---:|---:|---:|
| Ten sets | .125 | .129 | 2.6% worse [7.3 better, 14.5 worse] | **16.1% better [9.5, 22.6]** |
| RELLIS-3D | .132 | .352 | 166% worse [127, 232] | 18% worse [9 better, 45 worse] |
| HAMMER | .188 | .247 | 31% worse [13, 139] | 1% worse [14 better, 8 worse] |

- So most of the harm on these two sets is one number per set. This agrees with 2611.20518 on HAMMER.
- K40: half a step to the true lens gains 14.7% [8.3, 22.7] on seven sets, HAMMER 14% worse. Focal-gain: HAMMER .161 to .231 with the full step; a fraction fitted on other sets did not protect it.
- `experiments/R2/GATE1_RESULT.md`: signed error on RELLIS-3D goes from +.13 to +.34. `experiments/R4_final/A_lens/RESULT.md`: narrow view alone does not explain it, 0 of 5 models.
- With the true lens given, depth error **is** size error. "The size was too large" restates the finding; it is not a cause.
- **WRONG in the ideas file:** "the archive has no negative result for accurate external K". RELLIS-3D and HAMMER are such results, and the file itself lists Booster, 12.9% worse.

## 4. Not confirmed or not found
- A share of photos cropped after capture with the old tag kept. No paper found; only the floor above.
- The exact share of today's phone files with a 35 mm tag. All prevalence counts are from 2007 to 2017, and most count maker or model, not focal.
- Depth Pro 2 names "about 92M" Flickr photos and drops those without valid data (A.2). It is unclear if 92M is before or after, so it gives no share.
- The per-model zoom counts of 2612.32398; its supplement was not reachable from the HTML.
- Any published true-lens test on RELLIS-3D, and any proven cause of the shift.
- **For E28:** Metric3D v2 has a bias of +.400 on DIODE with the lens given (2611.20518, Table H.6); ln(1321/887) = .399 (computed). The other three lens-only models are at -.06, +.08 and +.03. If the paper used 1321, as our copy of the set does (42.35 degrees at 1,024 px), then three of four such models favour 1321; I did not check which value it used. 2612.32398 (Sec. 3) refuses DIODE's stated lens because every model sees one 1.1 to 1.4 times longer.
