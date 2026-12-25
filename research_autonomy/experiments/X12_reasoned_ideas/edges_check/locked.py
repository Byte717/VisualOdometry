"""File numbers of ETH3D photos in the old D001 records that belong to locked scenes (also terrace_2, to be safe). Names only."""
import csv
F = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D001_main/per_image.csv'
S = {(int(x['index']), x['scene']) for x in csv.DictReader(open(F)) if x['domain'] == 'eth3d'}
LOCKED = {i for i, s in S if s.startswith(('delivery_area', 'pipes', 'terrace'))}
def keep(path):
    b = path.split('/')[-1]; return not (b.startswith('eth3d') and int(b[-7:-4]) in LOCKED)
if __name__ == '__main__':
    print('eth3d photos', len({i for i, _ in S}), 'locked', {s: sum(t == s for _, t in S) for s in sorted({s for _, s in S}) if s.startswith(('delivery_area', 'pipes', 'terrace'))})
