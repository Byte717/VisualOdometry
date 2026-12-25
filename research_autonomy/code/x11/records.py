"""Records of Stage 1: one JSONL row per finished item, one summary JSON per part. A finished part is never written again; an unfinished one goes on where it stopped.
A failed code check may be tried again after a repair of the code, at most twice (SPEC section 8); every try keeps its own files (name.1.jsonl, name.1.json, name.2 ...)."""
import hashlib
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

CODE = ('data', 'net', 'cost', 'team', 'local', 'leaders', 'coupling', 'grouping', 'engine', 'records', 'planted', 'rounds', 'stage1')
TRIES = 3
STOP = 'STOP. Grouping is UNCLEAR: "our implementation did not pass its own checks".'


class Refused(Exception):
    """Nothing was run or written."""


class Unfinished(Exception):
    """The time is up; all finished items are saved."""


def code_digest() -> str:
    here = Path(__file__).parent; return hashlib.sha256(b''.join(f'{k}\n'.encode()+(here/f'{k}.py').read_bytes() for k in CODE)).hexdigest()[:16]


def replace(file: Path, text: str) -> None:
    part = file.with_name(f'{file.name}.{os.getpid()}'); part.write_text(text); part.rename(file)


def last_summary(folder: Path, name: str) -> dict | None:
    found = [json.loads(f.read_text()) for k in range(1, TRIES+1) if (f := folder/f'{name}.{k}.json').exists()]; return found[-1] if found else None


def needed(folder: Path, name: str) -> dict:
    """The summary of an earlier part. Refuses if that part is not finished or did not pass."""
    old = last_summary(folder, name)
    if old is None:
        raise Refused(f'"{name}" has to be finished first')
    if not old['passed']:
        raise Refused(f'"{name}" did not pass: {old["words"][-1]}')
    return old


class Part:
    def __init__(self, folder: Path, name: str, minutes: float = math.inf, code: str = None, machine: str = ''):
        self.folder, self.earlier, self.machine = folder, {}, machine; self.name, self.code, self.limit, self.begin, self.longest = name, code or code_digest(), minutes*60, time.perf_counter(), 0.
        folder.mkdir(parents=True, exist_ok=True); k = 1
        while (folder/f'{name}.{k}.json').exists():
            old = json.loads((folder/f'{name}.{k}.json').read_text())
            if old['passed'] or not old['code_check']:
                raise Refused(f'"{name}" is finished and is not run again. It said: '+' | '.join(old['words']))
            if k == TRIES:
                raise Refused(f'"{name}" failed after two repairs. {STOP}')
            if old['code'] == self.code:
                raise Refused(f'"{name}" failed with this very code; repair it first')
            k += 1
        self.file, self.summary, self.attempt = folder/f'{name}.{k}.jsonl', folder/f'{name}.{k}.json', k; self.rows = self.read()

    def read(self) -> dict:
        rows, good = {}, []; text = self.file.read_text() if self.file.exists() else ''; lines = text.splitlines()
        for i, line in enumerate(lines):
            try:
                row = json.loads(line)
            except ValueError:
                if i+1 < len(lines):
                    raise Refused(f'{self.file.name}: line {i+1} is broken')
                break                                                   # torn when the job was ended: that item is made again
            if row['code'] != self.code:
                raise Refused(f'{self.file.name} was begun with other code ({row["code"]}, now {self.code}); move it aside or go back to that code')
            if row['key'] in rows:
                raise Refused(f'{self.file.name}: "{row["key"]}" is there twice; did two jobs run at once?')
            rows[row['key']] = row; good.append(line+'\n')
        if text != ''.join(good):
            replace(self.file, ''.join(good))
        self.size = len(''.join(good).encode()); return rows

    def add(self, text: str) -> None:
        """Appends to the rows, or refuses if another job has written since. Opening the file shows its true size also on a shared disk."""
        with open(self.file, 'ab') as f:
            if f.tell() != self.size:
                raise Refused(f'{self.file.name} was changed by another job of this part; this job stops and writes nothing more. The rows are safe')
            f.write(text.encode()); f.flush(); os.fsync(f.fileno())
        self.size += len(text.encode())

    def do(self, key: str, act) -> dict:
        """The row of this item: from the file, or made now by act() and saved at once."""
        if key not in self.rows:
            now = time.perf_counter()
            if now-self.begin+1.2*self.longest > self.limit:
                raise Unfinished(f'"{self.name}": time is up, {len(self.rows)} items are saved. Give the same command again to go on.')
            self.add(''); made = act(); took = time.perf_counter()-now; self.longest = max(self.longest, took)
            line = json.dumps({'key': key, 'code': self.code, 'when': datetime.now().astimezone().isoformat(timespec='seconds'), 'machine': self.machine, 'took': round(took, 2), **made}); self.add(line+'\n')
            self.rows[key] = json.loads(line)
        return self.rows[key]

    def needs(self, name: str, same_code: bool = False) -> dict:
        """The summary of an earlier part; the code it ran with is written into the summary of this one. same_code: this part goes on with numbers of that one, so both must come from one code."""
        old = needed(self.folder, name)
        if same_code and old['code'] != self.code:
            raise Refused(f'"{name}" was made with other code ({old["code"]}, now {self.code}). Go back to that code, or the lead moves the files of "{name}" aside, writes down why, and runs it again')
        self.earlier[name] = old['code']; return old

    def finish(self, words: list, passed: bool, code_check: bool, **numbers) -> dict:
        """Writes the summary once and prints its words. code_check: a failure is a fault of the code and may be repaired; otherwise the result stands."""
        if self.summary.exists():
            raise Refused(f'{self.summary.name} is there already')
        self.add(''); machines = sorted({r.get('machine', '') for r in self.rows.values()})
        if len(machines) > 1:
            words = words+[f'The rows come from different machines ({", ".join(machines)}): their seconds cannot be compared.']
        if code_check and not passed:
            words = words+[STOP if self.attempt == TRIES else f'A code check failed. This says nothing about the idea. Repair the code, then give the same command again ({TRIES-self.attempt} of 2 repairs left).']
        text = json.dumps({'part': self.name, 'attempt': self.attempt, 'code': self.code, 'code_of_earlier_parts': self.earlier, 'when': datetime.now().astimezone().isoformat(timespec='seconds'), 'machines': machines, 'code_check': code_check, 'passed': bool(passed), 'words': words,
                           'gpu_hours_of_items': round(sum(r['took'] for r in self.rows.values())/3600, 3), **numbers}, indent=1)
        replace(self.summary, text); print('\n'.join(words), flush=True); return json.loads(text)
