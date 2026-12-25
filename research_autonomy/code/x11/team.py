"""The four GPUs of X11, two ways with the same calls. InTurn: one process plays all of them, one after the other. Processes: one process per GPU (torch.distributed).
`mine` says which GPUs this process plays; every loop of the engine runs over it. Every send is counted here, alike in both ways. part = None: a send for a report only, not counted."""
import torch
import torch.distributed as dist

from cost import Meter
from net import Weights


class InTurn:
    def __init__(self, meter: Meter):
        self.meter, self.size, self.mine = meter, meter.gpus, range(meter.gpus)

    @property
    def leads(self) -> bool:
        return 0 in self.mine

    def count(self, part: str | None, numbers: float) -> None:
        if part:
            self.meter.send(part, numbers)

    def gather(self, part: str | None, pieces: dict, sizes: list) -> list[torch.Tensor]:
        """Everybody gets the piece of every GPU (all-gather). sizes = numbers in each piece, known to all."""
        self.count(part, sum(sizes)*(self.size-1)); return self._gather(pieces, sizes)

    def to_first(self, part: str | None, pieces: dict, sizes: list) -> list[torch.Tensor] | None:
        """GPU 0 gets the piece of every GPU."""
        self.count(part, sum(sizes[1:])); return self._to_first(pieces, sizes)

    def from_first(self, part: str | None, x: torch.Tensor) -> torch.Tensor:
        """Everybody gets GPU 0's x; the others hand in a tensor of the same form."""
        self.count(part, x.numel()*(self.size-1)); return self._from_first(x)

    def total(self, part: str | None, pieces: dict) -> torch.Tensor:
        """Sum over the GPUs (ring all-reduce: each GPU sends 2 (G-1)/G of the numbers)."""
        x = sum(pieces.values()); self.count(part, 2*(self.size-1)*x.numel()); return self._total(x)

    def share(self, part: str, w: Weights, spans: list) -> None:
        """Every GPU has filled in its own rows of w; afterwards all rows are there."""
        rows = [w.rows(s) for s in spans]; sizes = [sum(r.numel() for r in own) for own in rows]
        self.count(part, sum(sizes)*(self.size-1)); self._share(rows, sizes)

    def move_units(self, part: str, states: list, old: torch.Tensor, new: torch.Tensor) -> int:
        """Adam's averages of every unit that changes its GPU go from the old one to the new one. old, new: layers x units."""
        n, C, L = states[0].shape.width, states[0].shape.outputs, len(old)
        moved = (old != new).sum(1).tolist(); self.count(part, len(states)*(sum(moved)*(n+1)+moved[L-1]*C)); self._move_units(states, old, new)
        return sum(moved)

    def wait(self) -> None: pass
    def _gather(self, pieces, sizes): return [pieces[g] for g in range(self.size)]
    def _to_first(self, pieces, sizes): return self._gather(pieces, sizes)
    def _from_first(self, x): return x
    def _total(self, x): return x
    def _share(self, rows, sizes): pass
    def _move_units(self, states, old, new): pass


class Processes(InTurn):
    def __init__(self, meter: Meter):
        super().__init__(meter); self.mine = range(dist.get_rank(), dist.get_rank()+1)
        if dist.get_world_size() != self.size:
            raise RuntimeError(f'{dist.get_world_size()} processes for {self.size} GPUs')

    def wait(self):
        dist.barrier()

    def _gather(self, pieces, sizes):
        x = pieces[self.mine[0]].contiguous(); top = max(sizes); form = x.shape[1:]     # pieces may differ in their first axis only
        per = max(1, form.numel()); send = x.new_zeros(top//per, *form); send[:len(x)] = x
        out = [torch.empty_like(send) for _ in sizes]; dist.all_gather(out, send)
        return [o[:k//per] for o, k in zip(out, sizes)]

    def _to_first(self, pieces, sizes):
        x = pieces[self.mine[0]].flatten(); send = x.new_zeros(max(sizes)); send[:len(x)] = x
        out = [torch.empty_like(send) for _ in sizes] if self.leads else None; dist.gather(send, out, dst=0)
        return [o[:k] for o, k in zip(out, sizes)] if self.leads else None

    def _from_first(self, x):
        x = x.contiguous(); dist.broadcast(x, src=0); return x

    def _total(self, x):
        x = x.contiguous(); dist.all_reduce(x); return x

    def _share(self, rows, sizes):
        flat = self._gather({self.mine[0]: torch.cat([r.flatten() for r in rows[self.mine[0]]])}, sizes)
        for own, got in zip(rows, flat):
            for r, piece in zip(own, got.split([r.numel() for r in own])):
                r.copy_(piece.view(r.shape))

    def _move_units(self, states, old, new):
        me = self.mine[0]; waiting, arrivals = [], []
        for a in range(self.size):
            for b in range(self.size):
                if a == b or me not in (a, b):
                    continue
                go = [torch.nonzero((o == a) & (k == b)).flatten() for o, k in zip(old, new)]
                places = [(t, i) for s in states for l, i in enumerate(go) for t in (s.W[l], s.b[l])+((s.U,) if l == len(go)-1 else ())]
                flat = torch.cat([t[i].flatten() for t, i in places])
                if not len(flat):
                    continue
                if me == a:
                    waiting.append((dist.isend(flat, b), flat))
                else:
                    waiting.append((dist.irecv(flat, a), flat)); arrivals.append((places, flat))
        for sending, _ in waiting:                                      # the tensors stay alive until all has arrived
            sending.wait()
        for places, flat in arrivals:
            for (t, i), piece in zip(places, flat.split([len(i)*t[0].numel() for t, i in places])):
                t[i] = piece.view(len(i), *t.shape[1:])
