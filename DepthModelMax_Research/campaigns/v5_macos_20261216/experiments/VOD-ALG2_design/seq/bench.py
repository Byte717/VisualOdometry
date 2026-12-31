from seq_common import *
def main(argc, *argv):
    log('start')
    bb, cfg = load_backbone()
    log(f'backbone loaded; params {sum(p.numel() for p in bb.parameters()):,}; cfg encoder {cfg.get("encoder")}')
    fr = frames('fid')
    h, g = image_tokens(bb, fr[0])
    log(f'tokens {tuple(h.shape)} grid {g}')
    t = time.time()
    with torch.no_grad():
        for blk in bb.blocks:
            h = blk(h)
    log(f'one forward {time.time()-t:.2f}s')
    a = torch.randn(1200, 4096); b = torch.randn(4096, 3403)
    t = time.time(); c = a @ b; dt = time.time()-t
    log(f'matmul 1200x4096x3403 fp32 {dt:.3f}s -> {2*1200*4096*3403/dt/1e9:.1f} GFLOP/s')
    a64 = torch.randn(1200, 3403, dtype=torch.float64)
    t = time.time(); c = a64.T @ a64; dt = time.time()-t
    log(f'gram 3403^2 x 1200 fp64 {dt:.3f}s -> {2*1200*3403**2/dt/1e9:.1f} GFLOP/s')
    a32 = a64.float()
    t = time.time(); c = a32.T @ a32; dt = time.time()-t
    log(f'gram fp32 {dt:.3f}s -> {2*1200*3403**2/dt/1e9:.1f} GFLOP/s')
    M = torch.randn(3403, 3403, dtype=torch.float64); M = M @ M.T / 3403 + torch.eye(3403, dtype=torch.float64)
    t = time.time(); L = torch.linalg.cholesky(M); dt = time.time()-t
    log(f'cholesky 3403 fp64 {dt:.3f}s')
    M4 = torch.randn(4096, 4096, dtype=torch.float64); M4 = M4 @ M4.T
    t = time.time(); e = torch.linalg.eigh(M4); dt = time.time()-t
    log(f'eigh 4096 fp64 {dt:.3f}s')
    return 0
if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
