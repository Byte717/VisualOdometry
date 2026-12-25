# Scrub note

The cluster login name was replaced by `$USER` in the files below (decision D52: the name stays out of Git; the history before this commit is not rewritten). Only those bytes changed. The old sha256 is the one recorded at freeze or run time; the new sha256 is the file as committed now.

| file | replacements | old sha256 | new sha256 |
|---|---|---|---|
| step1_zmed.out.txt | 5 | 64b853d52816ebbfa611cdfd06e5b0b732212bb1511b18098ae0b95b77e37fbe | 782d5af50b78db5ea79e3ef547aa4e4349e7cb5f38fca25899242d324fe69ced |
| step1b.out.txt | 4 | 927e5942a81ee20ff730be83eb34f08593bc994d38f192366e9dba8e2f4b0d76 | 85833afd54dc1b03e4133305d6dc9a9dc57b2e76aac6a8fb86ccb5221d61bf21 |
| step2/2a.out.txt | 4 | 1015586d6261a9dca4b2595231f1d9e661732ef3656fd938c6454f1a315c4f48 | a192c5a452088931bf5de3a1511ddd8764917b1a978ed3717a072c5122955c0d |
| step2/2b.out.txt | 4 | 615002d7e21a0f077660c47d67c1a8a06ccb5150f316233763c76539e7292e3c | 652ac3b12e00cda9afa2322d2023bd57a757323456224584e2e5746042562ef6 |
| step2/2b_first_stopped.out.txt | 14 | 2893dcf1e30f591fb4c4d2e9cf7090d528f5ed03e7334cd4f9b6fed9ecd5115c | 979c0779c5d998e01e7adb0c229d624aa7baad74fcecd8f0c78d4e4f8c528cd1 |
| step2/c4.out.txt | 4 | 5f3cbed1a5253199eebbd06a283151fda31e7dd5356e60fa6d9825e646d16723 | d87fe825f2dcb4a34b3f0f35f948182f34be59a42fab563c554a7679cb8d6db1 |
| step2/mark.out.txt | 4 | 895e08170684d15b5de528679a85c43135576ccb2c085de70b68888ab8adafcd | e1a4fcdf67057005089a66a7c485cbfab1a28558fa1f4df31ccabff88ee1dd9d |
