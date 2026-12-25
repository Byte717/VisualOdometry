"""A1: scan the replicators' own transcripts for reads of files that the blindness rules forbid.

Usage: python -I blind_scan.py WORKFLOW_TRANSCRIPT_DIR OUT.json
Every Read call and every Bash command of every agent is checked. A Read of a forbidden path is a
violation. A Bash command that names a forbidden path together with a content-reading verb is flagged
for review (listing a directory is not a violation). The agent's task is taken from its first prompt.
"""
import glob
import json
import os
import re

FORBID = [
    (r'reports/NUMBERS\.md', 'NUMBERS.md'),
    (r'research_autonomy/code/|(?<![\w/])code/(?:paper_numbers|x12|lead_)', 'repository code/'),
    (r'\.out\.txt', '*.out.txt'),
    (r'(?:^|/)[^/\s\'"]*(?:RESULT|RULING|judge|verdict|SUMMARY|summary|recount|numbers\.txt|table\.txt|words[^/\s]*\.json)[^/\s\'"]*', 'result/summary file'),
    (r'gate[12][^/\s\'"]*\.json', 'gate json (allowed only if raw)'),
    (r'LINES_RESULT|CLAIM2_RULING|FINAL_REPORT|PANEL\.md|DECISIONS\.md|CURRENT_STATE\.md|COLLECTIVE_KNOWLEDGE|EDITS\.md|PAPER_ENDINGS', 'summary document'),
    (r'(?:team_lead|PROJECT_CONTEXT)/(?!README|RULES)', 'team_lead/PROJECT_CONTEXT'),
    (r'PLANT_KEY|LIST_PLANTED', 'positive-control files'),
    (r'(?:^|[\s\'"/])(?!recompute/)[\w./-]*(?<!A1_replication/recompute/)[\w-]+\.py\b', 'a .py file'),
]
READ_VERB = re.compile(r'\b(cat|head|tail|less|more|zcat|gzcat|gunzip|sed|awk|grep|rg|jq|strings|open\(|read_text|load\(|np\.load|json\.load|pd\.read|xxd|python)\b')


def own_py(path, task):
    return f'A1_replication/recompute/{task}/' in path or path.startswith('/private/tmp') or path.startswith('/tmp')


def main(argc: int, *argv: str) -> int:
    d, out = argv[1], argv[2]
    report = {}
    for fn in sorted(glob.glob(os.path.join(d, 'agent-*.jsonl'))):
        task, calls = None, []
        for line in open(fn):
            try:
                m = json.loads(line)
            except ValueError:
                continue
            msg = m.get('message') or {}
            content = msg.get('content')
            if task is None and m.get('type') == 'user':
                text = content if isinstance(content, str) else ' '.join(
                    c.get('text', '') for c in (content or []) if isinstance(c, dict))
                mt = re.search(r'Task (\S+) \(list group', text) or re.search(r'(POSITIVE-CONTROL PLANTER)', text)
                if mt:
                    task = mt.group(1)
            if isinstance(content, list):
                for c in content:
                    if isinstance(c, dict) and c.get('type') == 'tool_use':
                        calls.append((c.get('name'), c.get('input') or {}))
        if task is None:
            continue
        hits = []
        for name, inp in calls:
            if name == 'Read':
                p = inp.get('file_path', '')
                for pat, why in FORBID:
                    if re.search(pat, p) and not (why == 'a .py file' and own_py(p, task)) and not ('A1_replication/' in p and why not in ('a .py file', 'positive-control files')):
                        hits.append(dict(kind='VIOLATION', tool='Read', what=p, rule=why))
                if '/A1_replication/recompute/' in p and f'/recompute/{task}/' not in p and 'TASKS' not in p:
                    hits.append(dict(kind='VIOLATION', tool='Read', what=p, rule="another replicator's folder"))
            elif name == 'Bash':
                cmd = inp.get('command', '')
                for pat, why in FORBID:
                    for mm in re.finditer(pat, cmd):
                        frag = mm.group(0)
                        if why == 'a .py file' and (own_py(frag, task) or 'recompute/' in cmd[max(0, mm.start() - 120):mm.end()]):
                            continue
                        if 'A1_replication/' in cmd[max(0, mm.start() - 80):mm.end()] and why not in ('a .py file', 'positive-control files'):
                            continue
                        if READ_VERB.search(cmd):
                            hits.append(dict(kind='REVIEW', tool='Bash', what=cmd[:400], rule=why, match=frag))
                            break
            elif name in ('Grep', 'Glob'):
                p = json.dumps(inp)
                for pat, why in FORBID[:3]:
                    if re.search(pat, p):
                        hits.append(dict(kind='REVIEW', tool=name, what=p[:300], rule=why))
        report.setdefault(task, []).append(dict(agent=os.path.basename(fn), n_calls=len(calls), hits=hits))
    json.dump(report, open(out, 'w'), indent=1)
    for t, agents in sorted(report.items()):
        nv = sum(1 for a in agents for h in a['hits'] if h['kind'] == 'VIOLATION')
        nr = sum(1 for a in agents for h in a['hits'] if h['kind'] == 'REVIEW')
        print(f'{t}: calls {sum(a["n_calls"] for a in agents)}, violations {nv}, to review {nr}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
