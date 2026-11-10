import argparse
import hashlib
import os, sys
import shutil
import stat
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

os.system('')  # lets legacy Windows consoles render ANSI colors
CYAN, GREEN, YELLOW, RED, MAGENTA = '36', '32', '33', '31', '1;35'


def log(msg: str, color: str = CYAN) -> None:
    print(f'\033[{color}m{msg}\033[0m' if sys.stdout.isatty() else msg, flush=True)


log('importing training dependencies...')
import cv2
import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
if __package__:
    from .model import DepthModel
    from .endpoints import getDists, probabilitiesToDepth
else:
    from model import DepthModel
    from endpoints import getDists, probabilitiesToDepth

# Keep the original images, teacher, labeled data, and 128-pixel preprocessing.
# Only the checkpoint and reports are separate from the original trainer.
IMAGES = ROOT.parent / 'train' / 'Images'
DATA = ROOT.parent / 'train' / 'data'
CKPT = ROOT / 'depthModelMax.pt'
REPORTS = ROOT / 'reports'
YOLO_WEIGHTS = ROOT.parent / 'train' / 'yolo26n-depth.pt'
SIZE = 128  # Match the original labeled arrays and image-processing pipeline.
EPOCHS, BATCH, LR, VAL_FRAC = 150, 2, 1e-4, 0.10  # BATCH is total images across all GPUs.
DMIN, DMAX, NUM_D = 0.5, 10.0, 32
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
POS_W = 0
REPORT_INTERVAL_BATCHES = 20
QUERY_CHUNK = 4  # Limit simultaneous queries per image to reduce peak VRAM.
NYU_ROOT = ROOT / 'data' / 'nyu_depth_v2'
NYU_URL = 'https://github.com/ultralytics/assets/releases/download/v0.0.0/nyu-depth-png.zip'
MEASURED_DEPTH = False



class TrainingReport:
    '''Write a readable, continuously updated record for one training run.'''

    def __init__(self, model: DepthModel) -> None:
        REPORTS.mkdir(parents=True, exist_ok=True)
        self.startedAt = datetime.now().astimezone()
        filename = self.startedAt.strftime('train-%Y%m%d-%H%M%S.txt')
        self.path = REPORTS / filename
        self.model = model
        self.status = 'RUNNING'
        self.phase = 'starting'
        self.note = 'Run created.'
        self.trainImages: int | None = None
        self.validationImages: int | None = None
        self.currentEpoch = 0
        self.currentBatch: int | None = None
        self.totalBatches: int | None = None
        self.bestValidationLoss: float | None = None
        self.epochs: list[tuple[int, float, float, float, bool]] = []
        self.evaluation: tuple[float, int] | None = None

    def setPhase(self, phase: str, note: str = '') -> None:
        self.phase = phase
        if note:
            self.note = note

    def setDataSplit(self, trainImages: int, validationImages: int) -> None:
        self.trainImages = trainImages
        self.validationImages = validationImages

    def startEpoch(self, epoch: int, totalBatches: int) -> None:
        self.currentEpoch = epoch
        self.currentBatch = 0
        self.totalBatches = totalBatches
        self.setPhase(f'training epoch {epoch} of {EPOCHS}')

    def setBatch(self, batch: int) -> None:
        self.currentBatch = batch

    def finishEpoch(
        self,
        epoch: int,
        trainLoss: float,
        validationLoss: float,
        zeroLoss: float,
        checkpointSaved: bool,
    ) -> None:
        self.epochs.append((epoch, trainLoss, validationLoss, zeroLoss, checkpointSaved))
        self.currentEpoch = epoch
        self.currentBatch = None
        self.totalBatches = None
        if checkpointSaved:
            self.bestValidationLoss = validationLoss
        self.setPhase(f'completed epoch {epoch} of {EPOCHS}')

    def setEvaluation(self, mse: float, pixelCount: int) -> None:
        self.evaluation = (mse, pixelCount)

    def finish(self, status: str, note: str) -> None:
        self.status = status
        self.setPhase(status.lower(), note)
        self.write()

    def _layerSummary(self) -> list[str]:
        lines = []
        for name, module in self.model.named_modules():
            if any(module.children()):
                continue
            parameterCount = sum(parameter.numel() for parameter in module.parameters(recurse=False))
            label = name or '<model>'
            lines.append(f'  {label:<40} {module.__class__.__name__:<24} {parameterCount:>12,}')
        return lines

    def _parameterSummary(self) -> list[str]:
        total = sum(parameter.numel() for parameter in self.model.parameters())
        trainable = sum(
            parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad
        )
        lines = [
            f'Total parameters:     {total:,}',
            f'Trainable parameters: {trainable:,}',
            '',
            'Parameters by major component:',
        ]
        for name, module in self.model.named_children():
            parameterCount = sum(parameter.numel() for parameter in module.parameters())
            lines.append(f'  {name:<24} {parameterCount:>12,}')
        return lines

    def write(self) -> None:
        model = self.model
        updatedAt = datetime.now().astimezone()
        lines = [
            'DEPTH MODEL TRAINING REPORT',
            '=' * 80,
            'This file is refreshed while training is active.',
            '',
            'RUN STATUS',
            '-' * 80,
            f'Status:        {self.status}',
            f'Phase:         {self.phase}',
            f'Started:       {self.startedAt.isoformat(timespec="seconds")}',
            f'Last updated:  {updatedAt.isoformat(timespec="seconds")}',
            f'Note:          {self.note}',
            '',
            'CONFIGURATION',
            '-' * 80,
            f'Data source:         {"NYU measured depth" if MEASURED_DEPTH else f"YOLO teacher: {YOLO_WEIGHTS}"}',
            f'Data directory:      {DATA}',
            f'Image size:          {SIZE} x {SIZE}',
            f'Patch size:          {model.chunkDim}',
            f'Token dimensions:    {model.tokenDim}',
            f'Depth query range:   {DMIN:.2f} m to {DMAX:.2f} m',
            f'Epochs requested:    {EPOCHS}',
            f'Batch size:          {BATCH}',
            f'Learning rate:       {LR:g}',
            f'Device:              {DEV}',
            '',
            'MODEL ARCHITECTURE',
            '-' * 80,
            str(self.model),
            '',
            'PARAMETER SUMMARY',
            '-' * 80,
            *self._parameterSummary(),
            '',
            'LEAF LAYERS AND THEIR DIRECT PARAMETERS',
            '-' * 80,
            f'  {"Layer":<40} {"Type":<24} {"Parameters":>12}',
            *self._layerSummary(),
            '',
            'DATA SPLIT',
            '-' * 80,
            f'Training images:     {self.trainImages if self.trainImages is not None else "not loaded"}',
            f'Validation images:   {self.validationImages if self.validationImages is not None else "not loaded"}',
            '',
            'PROGRESS',
            '-' * 80,
            f'Epochs completed:    {len(self.epochs)} of {EPOCHS}',
            f'Current epoch:       {self.currentEpoch if self.currentEpoch else "not started"}',
            f'Current batch:       {self.currentBatch if self.currentBatch is not None else "not running"}',
            f'Batches this epoch:  {self.totalBatches if self.totalBatches is not None else "not running"}',
            f'Best validation MSE: {self.bestValidationLoss:.6f}' if self.bestValidationLoss is not None else 'Best validation MSE: not available',
            '',
            'EPOCH HISTORY',
            '-' * 80,
        ]
        if self.epochs:
            lines.append(f'  {"Epoch":>5}  {"Train MSE":>12}  {"Validation MSE":>16}  {"Zero MSE":>12}  Checkpoint')
            for epoch, trainLoss, validationLoss, zeroLoss, checkpointSaved in self.epochs:
                checkpoint = 'best saved' if checkpointSaved else ''
                lines.append(f'  {epoch:>5}  {trainLoss:>12.6f}  {validationLoss:>16.6f}  {zeroLoss:>12.6f}  {checkpoint}')
        else:
            lines.append('  No completed epochs yet.')

        lines.extend(['', 'EVALUATION', '-' * 80])
        if self.evaluation is None:
            lines.append('  Evaluation has not completed yet.')
        else:
            mse, pixelCount = self.evaluation
            lines.extend((
                f'  Depth MSE:  {mse:.6f}',
                f'  Depth RMSE: {mse ** 0.5:.6f} m',
                f'  Pixels:     {pixelCount:,}',
            ))

        temporary = self.path.with_suffix('.tmp')
        temporary.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        temporary.replace(self.path)


def prepareNyu() -> None:
    """Download Ultralytics' NYU v2 PNG conversion and build local arrays.

    The archive's train and official test (named val) stay separate. The
    trainer creates its own validation subset only from the training portion.
    """
    train_data = NYU_ROOT / 'processed_train'
    test_data = NYU_ROOT / 'processed_test'
    required = ('images.npy', 'depth.npy', 'files.txt')
    if all((folder / name).is_file() for folder in (train_data, test_data) for name in required):
        log(f'NYU arrays already prepared in {NYU_ROOT}', GREEN)
        return

    NYU_ROOT.mkdir(parents=True, exist_ok=True)
    archive = NYU_ROOT / 'nyu-depth-png.zip'
    partial = NYU_ROOT / 'nyu-depth-png.zip.part'
    if not archive.is_file():
        log(f'Downloading NYU Depth V2 (~1.5 GB) to {archive}...', MAGENTA)
        # Reopening a partial file from scratch avoids accepting a truncated
        # file as complete when a server does not support range requests.
        with urllib.request.urlopen(NYU_URL, timeout=120) as response, partial.open('wb') as output:
            length = response.headers.get('Content-Length')
            with tqdm(total=int(length) if length else None, unit='B', unit_scale=True, desc='NYU download') as bar:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)
                    bar.update(len(block))
            if length and output.tell() != int(length):
                raise IOError('NYU download ended before the advertised length; rerun to retry')
        if not zipfile.is_zipfile(partial):
            raise ValueError('Downloaded NYU file is not a valid ZIP archive')
        partial.replace(archive)

    raw = NYU_ROOT / 'raw'
    raw.mkdir(exist_ok=True)
    root_path = raw.resolve()
    with zipfile.ZipFile(archive) as zipped:
        # Prevent an archive entry from escaping the dataset folder or creating
        # a symlink. Extracted files are only reused when their size matches.
        for member in tqdm(zipped.infolist(), desc='Unpacking NYU', unit='file'):
            destination = (raw / member.filename).resolve()
            if not destination.is_relative_to(root_path) or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f'Unsafe archive entry: {member.filename}')
            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.is_file() or destination.stat().st_size != member.file_size:
                temporary = destination.with_name(destination.name + '.part')
                with zipped.open(member) as source, temporary.open('wb') as output:
                    shutil.copyfileobj(source, output)
                temporary.replace(destination)

    candidates = list(raw.glob('**/images/train'))
    if len(candidates) != 1:
        raise ValueError(f'Expected one NYU images/train folder, found {len(candidates)}')
    dataset_root = candidates[0].parent.parent
    for split, output_dir in (('train', train_data), ('val', test_data)):
        images_root = dataset_root / 'images' / split
        depths_root = dataset_root / 'depth' / split
        image_paths = sorted(p for p in images_root.rglob('*') if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
        if not image_paths:
            raise ValueError(f'No images found in {images_root}')
        pairs = [(path, (depths_root / path.relative_to(images_root)).with_suffix('.png')) for path in image_paths]
        missing = [depth for _, depth in pairs if not depth.is_file()]
        if missing:
            raise FileNotFoundError(f'Missing NYU depth image, for example: {missing[0]}')
        output_dir.mkdir(parents=True, exist_ok=True)
        rgb_array = np.lib.format.open_memmap(output_dir / 'images.npy', 'w+', np.uint8, (len(pairs), SIZE, SIZE, 3))
        depth_array = np.lib.format.open_memmap(output_dir / 'depth.npy', 'w+', np.float32, (len(pairs), SIZE, SIZE))
        for index, (image_path, depth_path) in enumerate(tqdm(pairs, desc=f'Preparing NYU {split}', unit='image')):
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
            if image is None or depth is None or depth.ndim != 2 or depth.dtype != np.uint16:
                raise ValueError(f'Cannot decode expected RGB and uint16 depth: {image_path}, {depth_path}')
            if image.shape[:2] != depth.shape:
                raise ValueError(f'NYU RGB/depth dimensions differ: {image_path}, {depth_path}')
            rgb_array[index] = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            # NYU PNG stores millimeters. Nearest-neighbor preserves invalid 0s.
            depth_array[index] = cv2.resize(depth, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 1000.0
        rgb_array.flush()
        depth_array.flush()
        (output_dir / 'files.txt').write_text('\n'.join(str(path.relative_to(dataset_root)) for path, _ in pairs), encoding='utf-8')
        log(f'Prepared NYU {split}: {len(pairs):,} pairs in {output_dir}', GREEN)


def labelData() -> None:
    '''
    yolo26n-depth over every image in Images/ (category folders flattened away), saved as pairs:
    data/images.npy (N, SIZE, SIZE, 3) uint8 rgb | data/depth.npy (N, SIZE, SIZE) float16 meters | data/files.txt (source path per row)
    resumable: progress is checkpointed to data/files.part every 200 images, so Ctrl-C or a crash only costs the last <200
    '''
    from ultralytics import YOLO, __version__  # NYU measured-depth training does not need a YOLO teacher.
    log(f'=== 1/3 labeling with {YOLO_WEIGHTS} ===', MAGENTA)
    if tuple(map(int, __version__.split('.')[:3])) < (8, 4, 104):
        log(f'ultralytics {__version__} has no yolo26 depth task, need >=8.4.104: pip install -U ultralytics', RED)
        raise SystemExit(1)
    log('[1/4] loading the YOLO depth teacher (weights may download on first use)...')
    yolo = YOLO(str(YOLO_WEIGHTS))
    log('[2/4] scanning for images...')
    files = sorted(str(path) for path in IMAGES.rglob('*') if path.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    if not files:
        raise ValueError(f'No source images found in {IMAGES}')
    part, temporary, signature = DATA / 'files.part', DATA / 'files.tmp', f'{len(files)} {SIZE}'
    saved = part.read_text().splitlines() if part.exists() else []
    names = saved[1:] if saved[:1] == [signature] else []
    todo = sorted(set(files) - set(names))
    if len(todo) + len(names) != len(files):
        names, todo = [], files
    if names:
        log(f'resuming: {len(names):,}/{len(files):,} images were already labeled by an earlier run', YELLOW)

    log(f'[3/4] found {len(files):,} images, preparing the {SIZE}x{SIZE} output arrays in {DATA}...')
    DATA.mkdir(parents=True, exist_ok=True)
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
    images = np.load(DATA / 'images.npy', mmap_mode='r')
    depths = np.load(DATA / 'depth.npy', mmap_mode='r')
    if images.shape[1:] != (SIZE, SIZE, 3) or depths.shape[1:] != (SIZE, SIZE):
        raise ValueError(f'Cached arrays must match SIZE={SIZE}; choose a new DATA folder to relabel')
    if count < 2 or count > len(images) or count > len(depths):
        raise ValueError('Need at least two valid labeled pairs and matching arrays')
    return images, depths, count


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
        if MEASURED_DEPTH:
            # Invalid and out-of-range measurements must neither supply corner
            # queries nor train the model as if they were valid 0.5 m depths.
            values = depth[index].astype(np.float32)
            valid = np.isfinite(values) & (values >= DMIN) & (values <= DMAX)
            gray = cv2.cvtColor(imageBgr, cv2.COLOR_BGR2GRAY)
            corners = cv2.goodFeaturesToTrack(gray, 50, 0.01, 16, mask=valid.astype(np.uint8))
            pairs = []
            if corners is not None:
                safe_depth = np.where(valid, values, 1.0)
                for corner in corners:
                    x, y = map(int, corner.ravel())
                    distance = float(values[y, x])
                    target = np.minimum(safe_depth / distance, distance / safe_depth)
                    pairs.append((np.where(valid, target, -1.0), distance))
        else:
            pairs = getDists(imageBgr, depth[index], DMIN, DMAX) or []
        for target, distance in pairs:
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


def splitIdx(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Use the original deterministic image-level validation split."""
    if n < 2:
        raise ValueError('Need at least two images for a train/validation split')
    idx = np.random.default_rng(0).permutation(n)
    validation_count = max(1, min(n - 1, int(n * VAL_FRAC)))
    return idx[:validation_count], idx[validation_count:]


def packQueries(
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad each image's original corner queries so DataParallel can split images.

    The boolean mask prevents padding from contributing to loss or metrics.
    """
    images, which, distances, targets = batch
    counts = torch.bincount(which, minlength=images.shape[0])
    query_count = int(counts.max().item())
    packed_d = distances.new_full((images.shape[0], query_count), DMIN)
    packed_targets = targets.new_zeros((images.shape[0], query_count, *images.shape[-2:]))
    valid = torch.zeros((images.shape[0], query_count), dtype=torch.bool, device=images.device)
    for index in range(images.shape[0]):
        selected = which == index
        count = int(counts[index].item())
        packed_d[index, :count] = distances[selected]
        packed_targets[index, :count] = targets[selected]
        valid[index, :count] = True
    return images, packed_d, packed_targets, valid


def lossChunks(
    model: torch.nn.Module,
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    backward: bool,
) -> tuple[float, float, int]:
    """Accumulate the exact mean over real query pixels, excluding padding."""
    images, distances, targets, valid = packQueries(batch)
    total_queries = int(valid.sum().item())
    if not total_queries:
        return 0.0, 0.0, 0
    total_pixels = int((valid[:, :, None, None] & (targets >= 0)).sum().item())
    if not total_pixels:
        return 0.0, 0.0, 0
    total_loss, zero_loss = 0.0, 0.0
    for start in range(0, distances.shape[1], QUERY_CHUNK):
        end = min(start + QUERY_CHUNK, distances.shape[1])
        prediction = model(images, distances[:, start:end], False).float()
        target = targets[:, start:end]
        mask = valid[:, start:end, None, None] & (target >= 0)
        weighted_error = (1 + POS_W * target) * (prediction - target).square()
        chunk_sum = torch.where(mask, weighted_error, 0).sum()
        if backward:
            (chunk_sum / total_pixels).backward()  # One optimizer step after all query chunks.
        total_loss += float(chunk_sum.detach().item())
        zero_loss += float(torch.where(mask, (1 + POS_W * target) * target.square(), 0).sum().item())
    return total_loss, zero_loss, total_pixels


def probabilityMaps(model: torch.nn.Module, image: torch.Tensor, distances: torch.Tensor) -> torch.Tensor:
    """Return (B,Q,H,W) using the model's normal forward path."""
    distances = torch.as_tensor(distances, dtype=image.dtype, device=image.device).flatten()
    outputs = []
    for start in range(0, len(distances), QUERY_CHUNK):
        group = distances[start:start + QUERY_CHUNK].unsqueeze(0).expand(image.shape[0], -1)
        outputs.append(model(image, group, False).float())
    return torch.cat(outputs, dim=1)


def train(model: DepthModel, report: TrainingReport) -> None:
    log('=== 2/3 training on getDists ratio matrices ===', MAGENTA)
    imgs, deps, n = loadData()
    va, tr = splitIdx(n)
    report.setDataSplit(len(tr), len(va))
    report.setPhase('preparing model for training')
    report.write()
    model = model.to(DEV)
    gpu_count = torch.cuda.device_count() if DEV == 'cuda' else 0
    if gpu_count >= 2:
        parallel_model = torch.nn.DataParallel(model)  # Split the image batch and gather gradients across GPUs.
    else:
        parallel_model = model
    log(f'{len(tr):,} train / {len(va):,} val | device: {DEV} | GPUs: {gpu_count} | total image batch: {BATCH} | query chunk: {QUERY_CHUNK}')
    param_count = sum(parameter.numel() for parameter in model.parameters())
    log(f'Model parameters: {param_count:,} | approximate FP32 weights + gradients + Adam moments: {param_count * 16 / (1024 ** 3):.2f} GiB on the primary device (before activations and overhead)')
    if gpu_count > BATCH:
        log('Some GPUs will be idle: BATCH is smaller than the GPU count.', YELLOW)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best = float('inf')
    for e in range(EPOCHS):
        parallel_model.train()
        order = np.random.permutation(tr)
        totals = [0.0, 0]
        totalBatches = (len(order) + BATCH - 1) // BATCH
        report.startEpoch(e + 1, totalBatches)
        report.write()
        bar = tqdm(range(0, len(order), BATCH), desc=f'epoch {e + 1}/{EPOCHS}', colour='cyan')
        for batchIndex, i in enumerate(bar, start=1):
            report.setBatch(batchIndex)
            b = prep(imgs, deps, order[i:i + BATCH])
            if not len(b[1]):
                continue
            opt.zero_grad(set_to_none=True)
            loss_sum, _, pixels = lossChunks(parallel_model, b, backward=True)
            opt.step()
            totals[0] += loss_sum
            totals[1] += pixels
            bar.set_postfix(loss=f'{loss_sum / pixels:.5f}', avg=f'{totals[0] / totals[1]:.5f}')
            if batchIndex % REPORT_INTERVAL_BATCHES == 0:
                report.write()
        if not totals[1]:
            raise ValueError('Training images have no detectable corner queries')
        parallel_model.eval()
        validation_sum = zero_sum = validation_pixels = 0
        report.setPhase(f'validating epoch {e + 1} of {EPOCHS}')
        report.write()
        with torch.no_grad():
            for i in tqdm(range(0, len(va), BATCH), desc='  validating', colour='yellow', leave=False):
                b = prep(imgs, deps, va[i:i + BATCH])
                if not len(b[1]):
                    continue
                loss_sum, zero, pixels = lossChunks(parallel_model, b, backward=False)
                validation_sum += loss_sum
                zero_sum += zero
                validation_pixels += pixels
        if not validation_pixels:
            raise ValueError('Validation images have no detectable corner queries')
        val, zero = validation_sum / validation_pixels, zero_sum / validation_pixels
        train_loss = totals[0] / totals[1]
        better = val < best
        log(f'epoch {e + 1}/{EPOCHS} | train map mse {train_loss:.5f} | val map mse {val:.5f} (zeros {zero:.5f})' + (' | new best, saved' if better else ''), GREEN if better else CYAN)
        if better:
            best = val
            torch.save(model.state_dict(), CKPT)  # Save the unwrapped model for ordinary inference.
        report.finishEpoch(e + 1, train_loss, val, zero, better)
        report.write()
    log(f'training done | best val map mse {best:.5f} | weights: {CKPT}', GREEN)


def evaluate(use_all: bool = False) -> tuple[float, int]:
    """Use the original probability-to-depth fit on the held-out images."""
    log('=== 3/3 eval: fitted depth vs reference depth ===', MAGENTA)
    imgs, deps, n = loadData()
    va = np.arange(n) if use_all else splitIdx(n)[0]
    model = DepthModel().to(DEV)
    model.load_state_dict(torch.load(CKPT, map_location=DEV, weights_only=True))
    model.eval()
    query_model = torch.nn.DataParallel(model) if DEV == 'cuda' and torch.cuda.device_count() >= 2 else model
    distances = torch.linspace(DMIN, DMAX, NUM_D, device=DEV)
    squared_error = 0.0
    absolute_relative_error = 0.0
    within_125 = 0
    pixel_count = 0
    with torch.no_grad():
        for i in tqdm(range(0, len(va), BATCH), desc='  eval', colour='yellow'):
            ids = np.sort(va[i:i + BATCH])
            x = prep(imgs, deps, ids)[0]
            z = torch.from_numpy(deps[ids].astype(np.float32)).to(DEV)
            if MEASURED_DEPTH:
                valid = torch.isfinite(z) & (z >= DMIN) & (z <= DMAX)
            else:
                z = z.clamp(DMIN, DMAX)
                valid = torch.isfinite(z)
            probs = probabilityMaps(query_model, x, distances)
            depth = probabilitiesToDepth(probs, distances)  # Preserve the original ratio-curve fit.
            predicted, reference = depth[valid], z[valid]
            squared_error += float((predicted - reference).square().sum().item())
            absolute_relative_error += float(((predicted - reference).abs() / reference).sum().item())
            within_125 += int((torch.maximum(predicted / reference, reference / predicted) < 1.25).sum().item())
            pixel_count += reference.numel()
    if not pixel_count:
        raise ValueError('No valid reference depths in evaluation')
    mse = squared_error / pixel_count
    log(f'ratio-curve fit | mse {mse:.4f} (rmse {mse ** .5:.2f} m) | {pixel_count:,} pixels', GREEN)
    log(f'raw-scale, pixel-weighted abs_rel {absolute_relative_error / pixel_count:.4f} | delta1 {within_125 / pixel_count:.4f}', GREEN)
    return mse, pixel_count


def main(argc: int, *argv: str) -> int:
    global DATA, CKPT, YOLO_WEIGHTS, MEASURED_DEPTH
    parser = argparse.ArgumentParser(description='Train or evaluate the depth model.')
    parser.add_argument('action', nargs='?', choices=('train', 'eval', 'test', 'download'), default='train')
    parser.add_argument('--dataset', choices=('teacher', 'nyu'), default='teacher')
    parser.add_argument('--teacher-model', help='YOLO depth weights, for example yolo26x-depth.pt; uses a separate cache and checkpoint')
    parser.add_argument('--init-from', type=Path, help='Initialize model weights from an existing Max checkpoint before training')
    args = parser.parse_args(argv[1:])
    if args.teacher_model and args.dataset != 'teacher':
        parser.error('--teacher-model is only used with --dataset teacher')
    if args.action in ('download', 'test') and args.dataset != 'nyu':
        parser.error('download and test are available with --dataset nyu')
    if args.init_from and args.action != 'train':
        parser.error('--init-from can only be used with train')

    if args.dataset == 'nyu':
        MEASURED_DEPTH = True
        CKPT = ROOT / 'depthModelMax-nyu.pt'
        if args.action in ('download', 'train'):
            prepareNyu()
        DATA = NYU_ROOT / ('processed_test' if args.action == 'test' else 'processed_train')
        if not (DATA / 'files.txt').is_file():
            raise FileNotFoundError('NYU data is not ready; run: python depthModelMax/train.py download --dataset nyu')
        if args.action == 'download':
            return 0
    elif args.teacher_model:
        YOLO_WEIGHTS = args.teacher_model
        teacher_id = hashlib.sha256(args.teacher_model.encode('utf-8')).hexdigest()[:12]
        DATA = ROOT / 'data' / f'teacher-{teacher_id}'
        CKPT = ROOT / f'depthModelMax-teacher-{teacher_id}.pt'
        log(f'Teacher {YOLO_WEIGHTS}; label cache {DATA}; checkpoint {CKPT}', CYAN)

    model = DepthModel()
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location='cpu', weights_only=True))
        log(f'Initialized model weights from {args.init_from}; optimizer starts fresh', GREEN)
    report = TrainingReport(model)
    report.write()
    log(f'training report: {report.path}', GREEN)
    try:
        if args.action == 'train':
            if (DATA / 'files.txt').exists():
                log(f'found labeled data in {DATA}, skipping labeling', YELLOW)
            else:
                report.setPhase('creating labeled training data')
                report.write()
                labelData()
            train(model, report)
        report.setPhase('evaluating saved checkpoint')
        report.write()
        mse, pixelCount = evaluate(use_all=args.action == 'test')
    except KeyboardInterrupt:
        report.finish('INTERRUPTED', 'Training was stopped with Ctrl-C.')
        log(f'training interrupted | report: {report.path}', YELLOW)
        return 130
    except BaseException as error:
        report.finish('FAILED', f'{type(error).__name__}: {error}')
        raise

    report.setEvaluation(mse, pixelCount)
    report.finish('COMPLETED', 'Training and evaluation completed successfully.')
    log(f'training report: {report.path}', GREEN)
    return 0

if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
