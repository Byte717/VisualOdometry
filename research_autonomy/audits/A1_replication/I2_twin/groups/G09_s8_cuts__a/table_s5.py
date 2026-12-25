import json, numpy as np, collections, os


def main(argc: int, *argv: str) -> int:
    here = os.environ['TWIN_OUT']
    R = [json.loads(l) for l in open(here + '/geom_per_photo.jsonl')]
    S = collections.defaultdict(list)
    for r in R:
        S[r['set']].append(r)
    order = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER', 'ZEDD', 'RELLIS-3D', 'FIORD']
    out = {}
    for s in order:
        L = S[s]
        t = np.array([r['turn'] for r in L])
        hcheck = np.array([r.get('check_height_out', np.nan) / (2 * r['hy']) - 1 for r in L])
        d = dict(n=len(L), turn_median=float(np.median(t)), turn_min=float(t.min()), turn_max=float(t.max()))
        for k in ['share_pixels', 'share_turned', 'share_solid', 'share_width', 'share_ownplane']:
            v = np.array([r[k] for r in L])
            d[k + '_median'] = float(np.median(v)) * 100
            d[k + '_min'] = float(v.min()) * 100
        # alternative 'middle photo' = the photo with the median turn (lower middle for even n)
        idx = np.argsort(t, kind='stable')[(len(t) - 1) // 2]
        d['alt_photo_of_median_turn'] = L[idx]['id']
        d['alt_turn_of_that_photo'] = float(t[idx])
        d['alt_share_pixels_of_that_photo'] = L[idx]['share_pixels'] * 100
        d['alt_share_solid_of_that_photo'] = L[idx]['share_solid'] * 100
        tc = [r['turn_pixel_centre_convention'] for r in L if 'turn_pixel_centre_convention' in r]
        d['turn_median_pixel_centre_convention'] = float(np.median(tc)) if tc else None
        d['height_check_max_reldiff'] = float(np.nanmax(np.abs(hcheck))) if np.isfinite(hcheck).any() else None
        out[s] = d
        print(f"{s:10s} n={len(L):4d} turn med {d['turn_median']:.3f} | left% pix {d['share_pixels_median']:.2f} turned {d['share_turned_median']:.2f} solid {d['share_solid_median']:.2f} width {d['share_width_median']:.2f} own {d['share_ownplane_median']:.2f} | min pix {d['share_pixels_min']:.2f} | alt: turn {d['alt_turn_of_that_photo']:.3f} pix {d['alt_share_pixels_of_that_photo']:.2f} | hchk {d['height_check_max_reldiff']}")
    json.dump(out, open(here + '/table_s5.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
