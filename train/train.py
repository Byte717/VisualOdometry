import os, sys
from pathlib import Path

os.system('')  # lets legacy Windows consoles render ANSI colors
CYAN, GREEN, YELLOW, RED, MAGENTA = '36', '32', '33', '31', '1;35'


def log(msg: str, color: str = CYAN) -> None:
    print(f'\033[{color}m{msg}\033[0m' if sys.stdout.isatty() else msg, flush=True)


log('importing torch / ultralytics (slow on first start)...')
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from ultralytics import YOLO, __version__

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'depthModel'))  # model.py imports `components.*` / `ModelConstants` as top-level modules
from model import DepthModel
from components.chunking import chunkImage
from components.stitching import stitchChunks
from endpoints import getDists, probabilitiesToDepth

IMAGES, DATA, CKPT = ROOT / 'Images', ROOT / 'data', ROOT / 'depthModelCorners.pt'  # new name: depthModel.pt (dense gaussian targets) is not overwritten
SIZE = 128                         # stored image/depth size (fixed at labeling time, 256 = 4x the compute/storage)
EPOCHS, BATCH, LR, VAL_FRAC = 100, 8, 3e-4, 0.05
DMIN, DMAX, NUM_D = 0.5, 10.0, 16  # eval queries the model at D = linspace(DMIN, DMAX, NUM_D) meters; training distances (corner depths) are clamped to this range
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
POS_W = 0                          # map loss weight: a pixel counts 1 + POS_W * target. 0 = plain mse, the ratio targets are dense so there is no all-zeros collapse to fight


def labelData() -> None:
    '''
    yolo26n-depth over every image in Images/ (category folders flattened away), saved as pairs:
    data/images.npy (N, SIZE, SIZE, 3) uint8 rgb | data/depth.npy (N, SIZE, SIZE) float16 meters | data/files.txt (source path per row)
    resumable: progress is checkpointed to data/files.part every 200 images, so Ctrl-C or a crash only costs the last <200
    '''
    log('=== 1/3 labeling with yolo26n-depth ===', MAGENTA)
    if tuple(map(int, __version__.split('.')[:3])) < (8, 4, 104):
        log(f'ultralytics {__version__} has no yolo26 depth task, need >=8.4.104: pip install -U ultralytics', RED)
        raise SystemExit(1)
    log('[1/4] loading yolo26n-depth (ultralytics downloads the weights on first use)...')
    yolo = YOLO(str(ROOT / 'yolo26n-depth.pt'))
    log('[2/4] scanning for images...')
    files = sorted(str(path) for path in IMAGES.rglob('*') if path.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    part, temporary, signature = DATA / 'files.part', DATA / 'files.tmp', f'{len(files)} {SIZE}'
    saved = part.read_text().splitlines() if part.exists() else []
    names = saved[1:] if saved[:1] == [signature] else []
    todo = sorted(set(files) - set(names))
    if len(todo) + len(names) != len(files):
        names, todo = [], files
    if names:
        log(f'resuming: {len(names):,}/{len(files):,} images were already labeled by an earlier run', YELLOW)

    log(f'[3/4] found {len(files):,} images, preparing the {SIZE}x{SIZE} output arrays in {DATA}...')
    DATA.mkdir(exist_ok=True)
    mode = 'r+' if names else 'w+'
    images = np.lib.format.open_memmap(DATA / 'images.npy', mode, np.uint8, (len(files), SIZE, SIZE, 3))
    depths = np.lib.format.open_memmap(DATA / 'depth.npy', mode, np.float16, (len(files), SIZE, SIZE))

    def saveProgress() -> None:
        images.flush()
        depths.flush()
        temporary.write_text('\n'.join([signature] + names))
        temporary.replace(part)

    log('[4/4] running yolo on remaining images (Ctrl-C is safe; rerunning resumes)...')
    todoList = DATA / 'todo.txt'
    todoList.write_text('\n'.join(todo))
    results = yolo.predict(str(todoList), imgsz=768, stream=True, verbose=False) if todo else []
    bar = tqdm(results, total=len(files), initial=len(names), desc='labeling', unit='img', colour='green')
    for result in bar:
        images[len(names)] = cv2.resize(cv2.cvtColor(result.orig_img, cv2.COLOR_BGR2RGB), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        depths[len(names)] = cv2.resize(result.depth.data.float().cpu().numpy(), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        names.append(result.path)
        bar.set_postfix_str(Path(result.path).parent.name)
        if len(names) % 200 == 0:
            saveProgress()

    images.flush()
    depths.flush()
    (DATA / 'files.txt').write_text('\n'.join(names))
    part.unlink(missing_ok=True)
    todoList.unlink(missing_ok=True)
    log(f'labeling done: {len(names):,}/{len(files):,} pairs saved to {DATA} ({len(files) - len(names)} unreadable skipped)', GREEN)


def loadData() -> tuple[np.ndarray, np.ndarray, int]:
    '''images.npy / depth.npy memory-mapped, and n = rows actually filled.'''
    count = len((DATA / 'files.txt').read_text().splitlines())
    return np.load(DATA / 'images.npy', mmap_mode='r'), np.load(DATA / 'depth.npy', mmap_mode='r'), count


def prep(
    imgs: np.ndarray,
    deps: np.ndarray,
    ids: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    '''Prepare normalized images, corner query distances, and ratio-map targets.'''
    ids = np.sort(ids)
    rgb, depth = imgs[ids], deps[ids]
    which, distances, targets = [], [], []
    for index in range(len(ids)):
        imageBgr = cv2.cvtColor(rgb[index], cv2.COLOR_RGB2BGR)
        for target, distance in getDists(imageBgr, depth[index], DMIN, DMAX) or []:
            which.append(index)
            distances.append(float(distance))
            targets.append(target)
    images = (torch.from_numpy(rgb).to(DEV).permute(0, 3, 1, 2).float() / 255 - 0.45) / 0.25
    targetMaps = np.stack(targets) if targets else np.zeros((0, SIZE, SIZE), np.float32)
    return (
        images,
        torch.tensor(which, dtype=torch.long, device=DEV),
        torch.tensor(distances, dtype=torch.float32, device=DEV).clamp(DMIN, DMAX),
        torch.from_numpy(targetMaps).to(DEV),
    )


def posenc(height: int, width: int, dim: int) -> torch.Tensor:
    '''Create fixed 2D sine/cosine position codes for the chunk grid.'''
    frequencies = 1.0 / 10000 ** (torch.arange(dim // 4) / (dim // 4))
    rows = torch.arange(height)[:, None, None] * frequencies
    cols = torch.arange(width)[None, :, None] * frequencies
    rows = rows.expand(height, width, -1)
    cols = cols.expand(height, width, -1)
    return torch.cat(
        (rows.sin(), rows.cos(), cols.sin(), cols.cos()), dim=-1
    ).reshape(height * width, dim)


def modelMaps(
    model: DepthModel,
    image: torch.Tensor,
    which: torch.Tensor,
    distances: torch.Tensor,
) -> torch.Tensor:
    '''Return one sigmoid-normalized probability map for every image/query pair.'''
    batch, _, height, width = image.shape
    chunk_size = model.chunkDim
    tokens = model.chunkEncoder(
        chunkImage(image, chunk_size).flatten(0, 1)
    ).view(batch, -1, model.tokenDim)
    tokens = tokens + posenc(
        -(-height // chunk_size), -(-width // chunk_size), model.tokenDim
    ).to(image.device)
    tokens = tokens[which] + model.distanceEncoder(distances[:, None])[:, None]
    tokens = tokens.transpose(0, 1)
    tokens = model.attentionLayers(tokens, tokens, tokens, need_weights=False)[0]
    tokens = tokens.transpose(0, 1)
    maps = model.chunkDecoder(tokens).view(
        len(distances), -1, chunk_size, chunk_size
    )
    return torch.sigmoid(
        torch.stack(
            [stitchChunks(depth_map, (height, width), chunk_size) for depth_map in maps]
        )
    )


def probabilityMaps(
    model: DepthModel,
    image: torch.Tensor,
    distances: torch.Tensor,
) -> torch.Tensor:
    '''Query every distance for every image and return maps shaped ``(B, Q, H, W)``.'''
    batch, _, height, width = image.shape
    query_distances = torch.as_tensor(
        distances,
        dtype=image.dtype,
        device=image.device,
    ).flatten()
    which = torch.arange(batch, device=image.device).repeat_interleave(
        len(query_distances)
    )
    maps = modelMaps(model, image, which, query_distances.repeat(batch))
    return maps.view(batch, len(query_distances), height, width)


def splitIdx(n: int) -> tuple[np.ndarray, np.ndarray]:
    '''(val rows, train rows): a fixed split, so train() and evaluate() agree on which images are held out'''
    idx = np.random.default_rng(0).permutation(n)
    return idx[:int(n * VAL_FRAC)], idx[int(n * VAL_FRAC):]


def mapLoss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    '''mse, optionally weighted toward high-target pixels (POS_W, 0 by default since the ratio targets are dense)'''
    return ((1 + POS_W * target) * (pred - target) ** 2).mean()


def mapMse(
    model: DepthModel,
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:  # train: every query's map M(x, d) gets its own ratio matrix as the target, so no gradient flows through the reconstruction math
    x, which, d, target = batch
    return mapLoss(modelMaps(model, x, which, d), target)


def train() -> None:
    log('=== 2/3 training on getDists ratio matrices ===', MAGENTA)
    imgs, deps, n = loadData()
    va, tr = splitIdx(n)
    model = DepthModel().to(DEV)
    log(f'{len(tr):,} train / {len(va):,} val images | device: {DEV} | batch {BATCH} images (up to 50 queries each) | {EPOCHS} epochs')
    log(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}", GREEN)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    best = float('inf')
    for e in range(EPOCHS):
        model.train()
        order, losses = np.random.permutation(tr), []
        bar = tqdm(range(0, len(order), BATCH), desc=f'epoch {e + 1}/{EPOCHS}', colour='cyan')
        for i in bar:
            b = prep(imgs, deps, order[i:i + BATCH])
            if not len(b[1]): continue  # no corners in any of these images
            loss = mapMse(model, b)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
            bar.set_postfix(loss=f'{losses[-1]:.5f}', avg=f'{np.mean(losses):.5f}')
        model.eval()
        vals, zeros = [], []
        with torch.no_grad():
            for i in tqdm(range(0, len(va), BATCH), desc='  validating', colour='yellow', leave=False):
                b = prep(imgs, deps, va[i:i + BATCH])
                if not len(b[1]): continue
                vals.append(mapMse(model, b).item()); zeros.append(mapLoss(torch.zeros_like(b[3]), b[3]).item())
        val, zero = np.mean(vals), np.mean(zeros)
        better = val < best
        log(f'epoch {e + 1}/{EPOCHS} | train map mse {np.mean(losses):.5f} | val map mse {val:.5f} (predicting all zeros would be {zero:.5f})' + (' | new best, saved' if better else ''), GREEN if better else CYAN)
        if better:
            best = val
            torch.save(model.state_dict(), CKPT)
    log(f'training done | best val map mse {best:.5f} | weights: {CKPT}', GREEN)


def evaluate() -> None:
    '''
    2nd eval stage: query the saved weights at the NUM_D distances in D for every val image, turn those NUM_D probability maps into one depth map
    then recover depth by fitting each pixel to the ratio curve over those queries.
    '''
    log('=== 3/3 eval: depth maps from the model at D vs real depth ===', MAGENTA)
    imgs, deps, n = loadData()
    va, _ = splitIdx(n)
    model = DepthModel().to(DEV)
    model.load_state_dict(torch.load(CKPT, map_location=DEV))
    model.eval()
    D = torch.linspace(DMIN, DMAX, NUM_D, device=DEV)
    log(f'{len(va):,} val images | D = {D.cpu().numpy().round(2)} m | weights: {CKPT.name}')
    pred, real = [], []
    with torch.no_grad():
        for i in tqdm(range(0, len(va), BATCH), desc='  eval', colour='yellow'):
            ids = np.sort(va[i:i + BATCH])
            x = prep(imgs, deps, ids)[0]  # only the normalized images are needed here
            z = torch.from_numpy(deps[ids].astype(np.float32)).to(DEV).clamp(DMIN, DMAX)
            B, H, W = z.shape
            probs = probabilityMaps(model, x, D)
            pred.append(probabilitiesToDepth(probs, D).flatten())
            real.append(z.flatten())
    z = torch.cat(real)
    mse = F.mse_loss(torch.cat(pred), z).item()
    log(f'ratio-curve fit | mse {mse:.4f} (rmse {mse ** .5:.2f} m) | predicting the mean depth would be mse {z.var(unbiased=False).item():.4f} | {len(z):,} pixels', GREEN)


def main(argc: int, *argv: str) -> int:
    if 'eval' not in argv[1:]:  # `python train.py eval` skips labeling + training and evals the saved weights
        if (DATA / 'files.txt').exists():
            log(f'found labeled data in {DATA}, skipping labeling (delete that folder to relabel)', YELLOW)
        else:
            labelData()
        train()
    evaluate()
    return 0

if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
