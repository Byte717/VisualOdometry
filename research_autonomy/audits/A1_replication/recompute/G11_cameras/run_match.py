import json, subprocess, sys, base64, os
def main(argc, *argv):
    scan=argv[1]
    pairs=[p for p in json.load(open('diode_pairs.json')) if p['scan']==scan]
    src='PAIRS='+json.dumps(pairs)+'\n'+open('match_remote_body.py').read()
    pr=subprocess.run(['ilab','run','ilab1','nice -n 15 /common/users/$USER/vo/env/bin/python -I -'],input=src.encode(),capture_output=True)
    out=pr.stdout.decode(); err=pr.stderr.decode()
    os.makedirs('match',exist_ok=True)
    recs=None; npz=None
    for l in out.splitlines():
        if l.startswith('RECS '): recs=json.loads(l[5:])
        if l.startswith('NPZ '): npz=base64.b64decode(l[4:])
    if recs is None:
        print('FAILED', pr.returncode, err[-2000:]); return 1
    json.dump(recs,open('match/%s.json'%scan,'w'))
    open('match/%s.npz'%scan,'wb').write(npz)
    print(scan, len(pairs), 'ok', err.strip()[-300:])
    return 0
if __name__=='__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
