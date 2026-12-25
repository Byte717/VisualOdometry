"""A1b, run on iLab: download the public per-photo files of DIMED (HF dataset hljiang/DIMED, pinned commit) into
/common/users/$USER/A1b_dimed/<sha>/ and log url, size and sha256 of every file. Only results/main/<run>/<set>.jsonl
(the per-photo files; 308 files, about 168 MB). Cap 5 GB. Open link, no account, no click-through (dataset not gated)."""
import hashlib
import json
import os
import urllib.request


def main(argc: int, *argv: str) -> int:
    sha = '4e0fb8cb6f5b54ff21c3d92fbbaa3e3c1471870c'
    root = os.path.expanduser(f'/common/users/{os.environ["USER"]}/A1b_dimed/{sha}')
    tree = json.load(open(f'/common/users/{os.environ["USER"]}/A1b_dimed_tree.json'))
    files = [x for x in tree if x['type'] == 'file' and x['path'].endswith('.jsonl')]
    assert sum(x['size'] for x in files) < 5e9
    log, total = [], 0
    for x in files:
        url = f'https://huggingface.co/datasets/hljiang/DIMED/resolve/{sha}/{x["path"]}'
        dst = os.path.join(root, x['path'])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not (os.path.exists(dst) and os.path.getsize(dst) == x['size']):
            with urllib.request.urlopen(url, timeout=120) as r, open(dst + '.part', 'wb') as o:
                o.write(r.read())
            os.replace(dst + '.part', dst)
        b = open(dst, 'rb').read()
        total += len(b)
        assert total < 5e9
        log.append(dict(url=url, path=dst, size=len(b), size_listed=x['size'], sha256=hashlib.sha256(b).hexdigest(),
                        git_oid=x.get('oid')))
    json.dump(dict(dataset='hljiang/DIMED', revision=sha, licence='cc-by-4.0', gated=False, n_files=len(log),
                   bytes=total, files=log), open(os.path.join(root, 'DOWNLOAD_LOG.json'), 'w'), indent=1)
    bad = [x['path'] for x in log if x['size'] != x['size_listed']]
    print('files', len(log), 'bytes', total, 'size mismatches', len(bad))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
