# X21, step 0: is it the same type of sensor?
2026-12-24, before any data was fetched. Only text pages were read.

- **Redwood's camera:** Asus Xtion Live (download page). The makers write that it "was not manually calibrated" and that "Primesense default parameters are used" (code page).
- **NYUv2's camera:** Microsoft Kinect (NYU's page). In 2012 only the first Kinect existed, and it was "based on technology from Israeli company PrimeSense" (Wikipedia, Kinect). ASUS's Xtion "used PrimeSense's core 3D sensing solution" (Wikipedia, PrimeSense).
- **Answer: the same family** (PrimeSense). It is another unit and another product. No page read says that the chip or the optics are the same.
- **Laser:** FARO Focus 3D X330; the makers state 0.1 mm at 10 m (download page). Several positions per room, joined by FARO's software.
- **Depth files:** 640 x 480, 16-bit, millimetres, registered to the colour photo, focal length 525, centre (319.5, 239.5).
- **Important:** the makers themselves report a scale error from the missing calibration and allow a scale in their own alignment. They offer the alignment matrices of the rooms as a small file.
- **Difference to NYUv2:** NYU calibrated its Kinect and converted the raw values itself. Redwood uses the maker's defaults. So a constant factor of Redwood says nothing about NYUv2; only the spread from room to room and the bend with distance can be carried over.
- **Licence:** public domain, with a request to cite. Plain links to Google Drive. The conference site refused the paper's PDF, so the paper itself is not read.
- **Size:** bedroom: sequence 3.9 GB, laser 0.2 GB, poses 3.9 MB. All five rooms: 24.4 GB.
