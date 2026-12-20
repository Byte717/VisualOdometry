"""Validate predeclared group-disjoint development and unopened final cohorts."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def verify(path):
    payload = path.read_bytes()
    plan = json.loads(payload)
    if plan.get('final_opened') is not False or plan.get('selection_reads_final') is not False:
        raise ValueError('the final cohort must be unopened and inaccessible to selection')
    roles = ('training', 'development', 'final')
    datasets = plan.get('datasets', {})
    if set(datasets) != set(roles):
        raise ValueError('declare training, development and final roles')
    groups, fingerprints = {}, {}
    for role in roles:
        rows = datasets[role]
        if not rows:
            raise ValueError(f'{role} cohort is empty')
        groups[role], fingerprints[role] = set(), set()
        outdoor = set()
        for row in rows:
            group, sha = row['source_group'], row['rgb_sha256']
            if not isinstance(group, str) or not group or not re.fullmatch(r'[0-9a-f]{64}', sha):
                raise ValueError(f'{role} lacks a source group or lowercase RGB SHA-256')
            if sha in fingerprints[role]:
                raise ValueError(f'duplicate RGB identity within {role}')
            groups[role].add(group)
            fingerprints[role].add(sha)
            if row.get('real') is True and row.get('outdoor') is True and row.get('metric') is True:
                outdoor.add(group)
        if role != 'training' and len(outdoor) < 3:
            raise ValueError(f'{role} requires at least three independent real outdoor metric-depth groups')
    for i, left in enumerate(roles):
        for right in roles[i + 1:]:
            if groups[left] & groups[right] or fingerprints[left] & fingerprints[right]:
                raise ValueError(f'overlapping source group or exact RGB in {left} and {right}')
    return hashlib.sha256(payload).hexdigest()


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    args = parser.parse_args(argv[1:argc])
    print(verify(args.manifest))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
