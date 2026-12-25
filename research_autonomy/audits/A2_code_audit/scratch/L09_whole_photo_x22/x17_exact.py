"""L09: X17 judge with the fitted constant .040744 instead of .0407; prints only the constant lines.
usage: python x17_exact.py <RA root>"""
import json, sys
def main(argc, *argv):
    root = argv[1]; sys.path.insert(0, f'{root}/code/x17'); import judge as J
    J.CONST = json.load(open(f'{root}/results/r4_C1/verdict.json'))['shift']
    return J.main(2, 'judge.py', f'{root}/results/x17/records.jsonl')
if __name__ == '__main__':
    argv = sys.argv; exit(main(len(argv), *argv))
