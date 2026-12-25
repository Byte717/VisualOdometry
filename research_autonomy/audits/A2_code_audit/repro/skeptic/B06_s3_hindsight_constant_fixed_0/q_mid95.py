"""Middle 95% of the refitted constant over the seed-0 draws (to compare with the .0447 to .0772 of the earlier records)."""
import numpy as np
import skeptic_b06 as s


def main(argc: int, *argv: str) -> int:
    q, pt, fx, rf, qs, share = s.run(s.load(), 0)
    print(f'refit q over seed-0 draws: middle 95% [{np.percentile(qs, 2.5):.4f}, {np.percentile(qs, 97.5):.4f}], min-max [{qs.min():.4f}, {qs.max():.4f}]')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
