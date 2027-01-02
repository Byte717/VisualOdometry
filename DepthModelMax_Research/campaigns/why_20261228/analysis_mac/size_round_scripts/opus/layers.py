"""Class token, mean and spread of the patch tokens after every encoder block (clean photos), for probes of the size."""
import numpy as np
import torch

import common as C


def main(argc, *argv):
    clock = C.Clock()
    for m in argv[1:] or ('s0',):
        net = C.E.model(C.OURS[m])
        vit, keep = net.encoder.backbone, {'id': [], 'feat': []}
        outs = {}
        for n, b in enumerate(vit.blocks):
            b.register_forward_hook(lambda mod, i, o, n=n: outs.__setitem__(n, o))
        chunk = []

        def run():
            x = C.tensor([p[1] for p in chunk])
            with torch.no_grad():
                net.encoder(x, (30, 40))
                rows = []
                for n in range(12):
                    t = vit.norm(outs[n])
                    rows += [t[:, 0], t[:, 1:].mean(1), t[:, 1:].std(1)]
                f = torch.stack(rows, 1).cpu().numpy().astype(np.float16)               # photos x 36 x 384
            keep['id'] += [p[0] for p in chunk]
            keep['feat'].append(f)
            chunk.clear()
        for name in ('arkit_dev', 'hypersim_dev', 'arkit', 'hypersim'):
            for p in (C.dev(name) if name.endswith('_dev') else C.train(name)):
                chunk.append((p[0], p[2]))
                if len(chunk) == 8:
                    run()
            if chunk:
                run()
            clock(m, name)
        np.savez(C.HERE / ('layers_%s.npz' % m), id=np.array(keep['id']), feat=np.concatenate(keep['feat']))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
