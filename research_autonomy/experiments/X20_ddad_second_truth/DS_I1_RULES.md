# DS-I1: one moment, two calibrations. Rules, written before any number was seen
2026-12-25. Asked for by the team lead (small check, no second reader; a blind recount only if it changes a sentence of the paper). So far only the names and the structure of the files were looked at.

## Question
Four pairs of DDAD's validation scenes overlap in time: 000151+000172, 000152+000168, 000165+000185, 000170+000180. The same moment is in both scenes, each scene with its own calibration file. How different is the laser depth that the two scenes give to the same photo?

## Measuring (`ds_i1.py`)
- **Shared moment:** same camera, same photo file name and same laser file name in both scenes.
- **Laser to camera (T):** from the poses that the scene file gives for the laser and for the camera at that moment. The makers' tool places the points this way (from memory, not checked for our files). The calibration file gives the same quantity a second time; it is printed too.
- **Change (D):** T of the second scene times the inverse of T of the first. Per camera the median over the shared moments (turn vector and shift).
- **Photos:** all Table 4 photos of the 8 scenes, because a calibration holds for a whole scene. Of each, 1,500 random laser points.
- **Value of a photo:** each point is moved by D and drawn with the second scene's camera numbers. At its new pixel: ln(moved depth / depth that the first scene's laser has there, read as in X20). Median over the points. Always second scene over first.
- **Value of a pair:** median of its photos. Also printed: shift in pixels (rows, columns), difference of the focal lengths.
- **Size of one calibration's error:** s = root of (mean of the 4 squared values / 2), because a difference holds the error of both. One-sided 95% ends with 4 degrees of freedom: .649 s and 2.37 s.

## Controls
1. **The same photo twice:** val/000148/CAMERA_05 and val/001879/CAMERA_05 are one photo with two depth files. Points of the first file, moved by D, must hit a point of the second file (at most 1 pixel away in rows and columns, depth within 1%) in at least 80% of the cases. The share without moving is printed. If this fails with the poses but passes with the calibration files, the calibration files are used and this is said. If both fail: **"not measured"**.
2. **Planted tilt** of .15 degrees around the camera's horizontal axis: rows must move by focal length x tan(.15 degrees), within 5% (median).

## Words, fixed now
S = .0338 is the truth scatter that would explain all of DDAD's shared place part, .0239 explains half.

| Found | Word |
|---|---|
| all points move by less than .05 pixel and .0005 in ln | "the two calibrations are equal: nothing learned" |
| upper end at most .0239 (s at most .0101) | "what changes in the calibration between scenes gives at most half" |
| s at least .0239 (or .0338) | "calibration alone can reach half (or all)" |
| else | "open" |

## Limits
- The overlapping scenes come from the same drive. An error that both scenes share, for example one laser mounting for a whole day, is invisible here. So a small s does **not** clear the laser.
- 4 pairs give a size, not a verdict on 50 scenes.

## Amendment 1, before any number was seen
The first start stopped with an error, because no moment has the same laser file in both scenes. A look at names and times only: the photos are the same files, but the two scenes' laser files for them are stamped up to 20 ms apart. In that time the car moves, so T from the poses would mix the car's motion with the calibration. Therefore:
- Shared moment: same camera and same photo file name. The laser file may differ.
- **T comes from the calibration files only.** They hold for the whole scene and contain no motion. This is the second way that the rules above already allow. The poses are not used for the change D.
- New check, printed only: the turn from one camera to another at one moment, by the poses against the calibration file. If they agree, the poses contain the calibration of the file.
- Control 1 stays and decides if the word may be given. Laser points on moving cars can miss there.
