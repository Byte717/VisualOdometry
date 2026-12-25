"""Run judge.py and after.py with the exact constant of results/r4_C1/verdict.json instead of the rounded .0407; print to stdout.
usage: python exact_const.py <RA root> judge|after"""
import json, sys
def main(argc, *argv):
    root = argv[1]; sys.path.insert(0, f'{root}/code/x22')
    import judge as J
    J.CONST = json.load(open(f'{root}/results/r4_C1/verdict.json'))['shift']
    if argv[2] == 'judge': return J.main(3, 'judge.py', f'{root}/results/x22', f'{root}/results/x17/records.jsonl')
    import after as A
    return A.main(2, 'after.py', f'{root}/results/x22')
if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
