"""Data of X11 (SPEC sections 2 and 3): Fashion-MNIST with MD5 check, one fixed split, the fixed random first map, the image order; and made-up images for building.
usage: python data.py split      writes the split lists once and prints their size and hash (reads the two training files, trains nothing)
The two test files are refused unless the later final scoring asks for them."""
import gzip
import hashlib
import os
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

FILES = {'train-images-idx3-ubyte.gz': '8d4fb7e6c68d591d4c3dfef9ec88bf0d', 'train-labels-idx1-ubyte.gz': '25c81989df183df01b3e8a0aad5dffbe',
         't10k-images-idx3-ubyte.gz': 'bef4ecab320f06d8554ea6380940ec79', 't10k-labels-idx1-ubyte.gz': 'bb300cfdad3c16e7a12a480ee83cd310'}
SPLIT_SEED = 0
PER_CLASS = (5000, 500, 500)        # train, dev-A, dev-B


def campaign() -> Path:
    return Path('/common/users')/os.environ['USER']/'vo'


def rng(seed: int, purpose: str) -> torch.Generator:
    """Random numbers for one purpose. Always made on the CPU, so that every GPU type and every process sees the same ones."""
    return torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f'{seed} {purpose}'.encode()).digest()[:7], 'big'))


def read(name: str, folder: Path = None, sums: dict = FILES, final_scoring: bool = False) -> np.ndarray:
    if name.startswith('t10k') and not final_scoring:
        raise PermissionError(f'{name}: the test images are read once, by the final scoring only')
    raw = ((folder or campaign()/'data/fashion_mnist')/name).read_bytes()
    if hashlib.md5(raw).hexdigest() != sums[name]:
        raise ValueError(f'{name}: MD5 differs from the published one')
    raw = gzip.decompress(raw); axes = raw[3]
    return np.frombuffer(raw, np.uint8, offset=4+4*axes).reshape(np.frombuffer(raw, '>i4', axes, 4))


def split(labels: np.ndarray, sizes=PER_CLASS, seed: int = SPLIT_SEED) -> list[np.ndarray]:
    """Index lists for train, dev-A and dev-B, balanced by class."""
    draw = np.random.default_rng(seed); parts = [[], [], []]
    for c in np.unique(labels):
        own = draw.permutation(np.flatnonzero(labels == c))
        if len(own) != sum(sizes):
            raise ValueError(f'class {c}: {len(own)} images, expected {sum(sizes)}')
        for part, piece in zip(parts, np.split(own, np.cumsum(sizes)[:-1])):
            part.append(piece)
    return [np.sort(np.concatenate(p)) for p in parts]


def saved_split(labels: np.ndarray, file: Path) -> list[np.ndarray]:
    """The split from its file; the first call writes the file, every later call must find the same lists."""
    lists = split(labels)
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True); part = file.with_suffix(f'.{os.getpid()}.npz')
        np.savez_compressed(part, train=lists[0], devA=lists[1], devB=lists[2]); part.rename(file)
    with np.load(file) as old:
        if not all(np.array_equal(old[k], v) for k, v in zip(('train', 'devA', 'devB'), lists)):
            raise ValueError(f'{file} holds another split')
    return lists


class Images(NamedTuple):
    pixels: torch.Tensor        # scaled, one row per image: train, then dev-A, then dev-B
    labels: torch.Tensor        # images x heads
    sizes: tuple                # number of images in the three parts


class Data(NamedTuple):
    x: torch.Tensor             # outputs of the fixed random map
    t: torch.Tensor             # one-hot labels, classes of all heads side by side
    sizes: tuple


def fashion(device: str = 'cpu') -> Images:
    pixels, labels = read('train-images-idx3-ubyte.gz'), read('train-labels-idx1-ubyte.gz')
    lists = saved_split(labels, campaign()/'results/x11/split_seed0.npz'); order = np.concatenate(lists)
    x = torch.from_numpy(pixels.reshape(len(pixels), -1)[order]).to(device).float()/255
    train = x[:len(lists[0])]; x = (x-train.mean())/train.std()
    return Images(x, torch.from_numpy(labels[order].astype(np.int64)).to(device)[:, None], tuple(map(len, lists)))


def made_up(sizes=(50000, 5000, 5000), pixels: int = 784, seed: int = 0, noise: float = 1.5, classes: int = 10, device: str = 'cpu', dtype=torch.float32) -> Images:
    """Random images around one random picture per class. No real image is read."""
    g = rng(seed, 'made-up'); n = sum(sizes); y = torch.randint(classes, (n,), generator=g)
    x = torch.randn(classes, pixels, generator=g, dtype=dtype)[y]+noise*torch.randn(n, pixels, generator=g, dtype=dtype)
    return Images(((x-x.mean())/x.std()).to(device), y.to(device)[:, None], tuple(sizes))


def features(images: Images, seed: int, width: int, classes: int = 10) -> Data:
    """The first map: Gaussian weights with variance 1/inputs, then ReLU. Drawn from the run seed, applied once."""
    p = images.pixels; first = torch.randn(p.shape[1], width, generator=rng(seed, 'first map'), dtype=torch.float64)/p.shape[1]**.5
    x = torch.cat([(q@first.to(p)).relu_() for q in p.split(10000)])
    return Data(x, torch.nn.functional.one_hot(images.labels, classes).flatten(1).to(p), images.sizes)


class Stream:
    """The image order of one seed: shuffled epochs, one after the other. All arms walk along the same order."""

    def __init__(self, seed: int, images: int, device: str = 'cpu', same_for_all: bool = False):
        self.draw, self.images, self.device, self.same = rng(seed, 'images'), images, device, same_for_all
        self.waiting = torch.empty(0, dtype=torch.int64, device=device)

    def take(self, gpus: int, count: int) -> torch.Tensor:
        """The next images, one row per GPU. same_for_all (code check 1 only): every GPU gets the same row."""
        need = count if self.same else gpus*count
        while len(self.waiting) < need:
            self.waiting = torch.cat([self.waiting, torch.randperm(self.images, generator=self.draw).to(self.device)])
        rows, self.waiting = self.waiting[:need], self.waiting[need:]
        return rows.expand(gpus, count) if self.same else rows.view(gpus, count)


def main(argc: int, *argv: str) -> int:
    if argc != 2 or argv[1] != 'split':
        print(__doc__); return 2
    for name, part in zip(('train', 'devA', 'devB'), saved_split(read('train-labels-idx1-ubyte.gz'), campaign()/'results/x11/split_seed0.npz')):
        print(name, len(part), 'sha256', hashlib.sha256(part.astype('<i8').tobytes()).hexdigest()[:16])
    return 0


if __name__ == '__main__':
    sys.exit(main(len(sys.argv), *sys.argv))
