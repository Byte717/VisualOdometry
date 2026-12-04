"""Detached preflight-and-campaign startup and a read-only terminal monitor."""

from __future__ import annotations

import argparse
import fcntl
import importlib
import importlib.metadata
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

from . import config as C
from .common import FileLock, Paths, now, read_json, tail_text, write_json

RUNTIME_PACKAGES = {
    'scipy': ('scipy', 'scipy>=1.8'), 'numpy': ('numpy', 'numpy>=2'),
    'cv2': ('opencv-python-headless', 'opencv-python-headless'), 'PIL': ('Pillow', 'Pillow'),
    'huggingface_hub': ('huggingface-hub', 'huggingface-hub'), 'requests': ('requests', 'requests'),
    'tqdm': ('tqdm', 'tqdm'), 'filelock': ('filelock', 'filelock'), 'fsspec': ('fsspec', 'fsspec'),
    'yaml': ('PyYAML', 'PyYAML'), 'packaging': ('packaging', 'packaging'), 'httpx': ('httpx', 'httpx'),
    'certifi': ('certifi', 'certifi'), 'urllib3': ('urllib3', 'urllib3'), 'idna': ('idna', 'idna'),
    'charset_normalizer': ('charset-normalizer', 'charset-normalizer'),
    'typing_extensions': ('typing_extensions', 'typing_extensions'), 'safetensors': ('safetensors', 'safetensors'),
    'einops': ('einops', 'einops'), 'sympy': ('sympy', 'sympy'), 'networkx': ('networkx', 'networkx'),
    'jinja2': ('Jinja2', 'Jinja2'), 'markupsafe': ('MarkupSafe', 'MarkupSafe'), 'mpmath': ('mpmath', 'mpmath'),
    'matplotlib': ('matplotlib', 'matplotlib'), 'trimesh': ('trimesh', 'trimesh'), 'moderngl': ('moderngl', 'moderngl'),
    'h5py': ('h5py', 'h5py'),
}


def bootstrap_lock(P: Paths) -> Path:
    return P.state / 'bootstrap.lock'


def lock_is_held(path: Path) -> bool:
    """Inspect an existing lock without creating a file or directory."""
    try:
        with path.open('r') as handle:
            try:
                # A shared probe conflicts with the launcher's exclusive lock and works on read-only Linux descriptors.
                fcntl.flock(handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            return False
    except FileNotFoundError:
        return False


def bootstrap_status(P: Paths, phase: str, message: str, **extra: Any) -> None:
    write_json(P.state / 'bootstrap.json', {'phase': phase, 'message': message, 'updated': now(), **extra})


def prepare_required_source(P: Paths, ccfg: C.CampaignConfig) -> None:
    """Install absent pinned MoGe source and helpers, without replacing existing packages or dependencies."""
    from . import preflight, registry
    specs = [registry.get(cid) for cid in ccfg.enabled_models]
    commits = {spec.code_commit for spec in specs if spec.family == 'moge'}
    if len(commits) != 1 or any(spec.family != 'moge' for spec in specs):
        raise RuntimeError('enabled models do not share the pinned MoGe source')
    commit = commits.pop()
    sources = [('moge', 'moge', f'git+https://github.com/microsoft/MoGe.git@{commit}'),
               ('utils3d_moge', 'utils3d_moge', 'git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37'),
               ('flex_gemm', 'flex_gemm', 'git+https://github.com/JeffreyXiang/FlexGEMM.git@b2fadb29d41846c7981ade6801ffc689fae119cf')]
    if importlib.util.find_spec('triton') is None:
        requirements = importlib.metadata.requires('torch') or []
        pins = [match.group(1) for req in requirements if (match := re.match(r'^\s*triton\s*(==\s*[^;\s]+)', req, re.I))]
        if len(set(pins)) != 1:
            raise RuntimeError('Triton is missing and the existing PyTorch does not declare one exact Triton version; '
                               'inspect the V3 environment before installing it')
        sources.append(('triton', 'triton', 'triton' + pins[0].replace(' ', '')))
    missing = []
    for module, distribution, url in sources:
        found = importlib.util.find_spec(module)
        if found is not None:
            if module == 'moge':
                preflight.verify_installed_source('moge', commit)
            continue
        try:
            importlib.metadata.distribution(distribution)
        except importlib.metadata.PackageNotFoundError:
            missing.append((module, url))
        else:
            raise RuntimeError(f'{distribution} distribution exists but {module} is not importable; preserve the environment and inspect it')
    if missing:
        names = ', '.join(module for module, _ in missing)
        bootstrap_status(P, 'preparing', 'Installing missing pinned MoGe source packages: ' + names, pid=os.getpid())
        print('Installing missing pinned MoGe source packages without changing dependencies: ' + names, flush=True)
        command = [str(P.python) if P.python.exists() else sys.executable, '-m', 'pip', 'install', '--no-deps',
                   '--disable-pip-version-check', *[url for _, url in missing]]
        result = subprocess.run(command, check=False)
        if result.returncode != 0:
            raise RuntimeError('MoGe source installation failed; see startup log for details')
        importlib.invalidate_caches()
    # Existing unverified source is never replaced or accepted; preflight applies the same check again.
    preflight.verify_installed_source('moge', commit)


def install_missing_runtime(P: Paths, module: str, update_status: bool = True) -> None:
    """Install a known missing import without changing the versions already in the V3 environment."""
    root = module.split('.')[0]
    if root not in RUNTIME_PACKAGES:
        raise RuntimeError(f'Missing module {module!r} is not in the supported MoGe runtime package list')
    distribution, requirement = RUNTIME_PACKAGES[root]
    if importlib.util.find_spec(root) is not None:
        raise RuntimeError(f'{module}: an existing {root} package is present but incomplete; it was not replaced')
    try:
        importlib.metadata.distribution(distribution)
    except importlib.metadata.PackageNotFoundError:
        pass
    else:
        raise RuntimeError(f'{distribution} distribution already exists but {module} is unavailable; it was not replaced')
    if update_status:
        bootstrap_status(P, 'preparing', f'Installing missing runtime dependency: {distribution}.', pid=os.getpid())
    print(f'Installing missing runtime dependency: {distribution} (existing package versions are protected)', flush=True)
    installed = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get('Name')
        if name and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', name):
            installed.setdefault(name.lower().replace('_', '-').replace('.', '-'), (name, dist.version))
    with tempfile.TemporaryDirectory(prefix='v4-pip-constraints-') as tmp:
        constraint = Path(tmp) / 'installed.txt'
        constraint.write_text(''.join(f'{name}=={version}\n' for name, version in installed.values()), encoding='utf-8')
        command = [str(P.python) if P.python.exists() else sys.executable, '-m', 'pip', 'install',
                   '--disable-pip-version-check', '--constraint', str(constraint), requirement]
        result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise RuntimeError(f'Installing {distribution} failed; existing package versions were protected. See startup log.')
    importlib.invalidate_caches()


def prepare_runtime_imports(P: Paths) -> None:
    """Probe the two MoGe imports in a fresh process and install supported missing dependencies."""
    bootstrap_status(P, 'checking', 'Checking MoGe runtime imports (no model initialization).', pid=os.getpid())
    code = ('import importlib,sys,traceback\n'
            'try:\n'
            ' importlib.import_module("moge.model.v2")\n'
            ' importlib.import_module("moge.model.v3")\n'
            'except ModuleNotFoundError as error:\n'
            ' print("V4_MISSING_MODULE:" + str(error.name), flush=True); sys.exit(42)\n'
            'except Exception:\n'
            ' traceback.print_exc(); sys.exit(1)\n'
            'print("MoGe runtime imports available", flush=True)\n')
    attempted = set()
    while True:
        proc = subprocess.run([str(P.python) if P.python.exists() else sys.executable, '-c', code],
                              capture_output=True, text=True, timeout=120, check=False)
        if proc.stdout.strip():
            print(proc.stdout.strip(), flush=True)
        if proc.returncode == 0:
            return
        missing = next((line.partition(':')[2].strip() for line in proc.stdout.splitlines()
                        if line.startswith('V4_MISSING_MODULE:')), None)
        if proc.returncode != 42 or not missing:
            raise RuntimeError(f'MoGe runtime import failed: {(proc.stderr or proc.stdout)[-1500:]}')
        if missing in attempted:
            raise RuntimeError(f'MoGe runtime import still cannot find {missing} after installation')
        attempted.add(missing)
        install_missing_runtime(P, missing)
        bootstrap_status(P, 'checking', 'Rechecking MoGe runtime imports (no model initialization).', pid=os.getpid())


def prepare_required_models(P: Paths, ccfg: C.CampaignConfig) -> None:
    """Reuse verified checkpoints and download only missing enabled models within the campaign budget."""
    from . import registry
    statuses = {}
    for cid in ccfg.enabled_models:
        bootstrap_status(P, 'checking', f'Verifying cached checkpoint: {cid}.', pid=os.getpid())
        print(f'Verifying cached checkpoint: {cid}', flush=True)
        statuses[cid] = registry.verify(cid, P.hf)
    invalid = [f'{cid}: {status.reason}' for cid, status in statuses.items() if status.state not in ('verified', 'missing')]
    if invalid:
        raise RuntimeError('Existing checkpoint failed verification and was preserved: ' + '; '.join(invalid))
    missing = [cid for cid, status in statuses.items() if status.state == 'missing']
    if not missing:
        print('Required MoGe checkpoints are already verified.', flush=True)
        return
    bootstrap_status(P, 'preparing', 'Downloading missing required MoGe checkpoints: ' + ', '.join(missing), pid=os.getpid())
    print('Preparing missing required MoGe checkpoints: ' + ', '.join(missing), flush=True)
    # Run the online preparation in a separate interpreter: Hugging Face caches offline settings at import time.
    # The bootstrap and preflight remain offline, even if the download library was already imported.
    env = {**os.environ, 'MAX_HOME': str(P.home), 'MAX_RUNS': str(P.runs), 'HF_HOME': str(P.hf)}
    env.pop('HF_HUB_OFFLINE', None)
    env.pop('TRANSFORMERS_OFFLINE', None)
    command = [str(P.python) if P.python.exists() else sys.executable, '-m', 'depthModelMax.v4.cli',
               '--runs', str(P.runs), 'prepare', '--datasets', '', '--models', ','.join(missing),
               '--max-download-gb', str(ccfg.max_download_gb)]
    result = subprocess.run(command, env=env, cwd=str(Path(__file__).resolve().parents[2]), check=False)
    if result.returncode != 0:
        raise RuntimeError('Required checkpoint preparation failed; see startup log for details')
    for cid in ccfg.enabled_models:
        status = registry.verify(cid, P.hf)
        if not status.ok:
            raise RuntimeError(f'{cid}: checkpoint verification failed after preparation: {status.reason}')


def prepare_required_datasets(P: Paths, ccfg: C.CampaignConfig, update_status: bool = True) -> None:
    """Prepare missing configured caches on Linux, preserving existing incomplete data and the download budget."""
    if sys.platform != 'linux':
        raise RuntimeError('dataset preparation for V4 is restricted to Linux')
    from .datasets import split_ready
    lock = FileLock(P.state / 'prepare-datasets.lock')
    if not lock.acquire():
        raise RuntimeError('another V4 dataset preparation is already running')
    try:
        required = {'nyu': ('train', 'test'), 'diode': ('train', 'val_indoor', 'val_outdoor'),
                    'hypersim': ('train',), 'vkitti2': ('train',)}
        touched = {'nyu': ('train', 'test'), 'diode': ('train', 'train_indoor', 'train_outdoor', 'val_indoor', 'val_outdoor'),
                   'hypersim': ('train', 'val', 'test'), 'vkitti2': ('train', 'val')}
        configured = [part.partition(':')[0].strip() for part in C.DataSpec().datasets.split(',') if part.strip()]
        unknown = set(configured) - set(required)
        if unknown:
            raise RuntimeError(f'no verified automatic preparation for configured datasets: {sorted(unknown)}')
        missing = [name for name in configured if any(not split_ready(P.data / name / split)[0] for split in required[name])]
        if not missing:
            print('All configured dataset caches are already available.', flush=True)
            return
        for name in missing:
            for split in touched[name]:
                target = P.data / name / split
                if (target.exists() or target.is_symlink()) and not split_ready(target)[0]:
                    raise RuntimeError(f'existing incomplete dataset cache preserved: {target}; inspect it before preparation')
                if target.parent.is_dir() and any(target.parent.glob(f'{split}.tmp-*')):
                    raise RuntimeError(f'existing partial dataset preparation preserved: {target.parent}/{split}.tmp-*')
        if 'hypersim' in missing and importlib.util.find_spec('h5py') is None:
            install_missing_runtime(P, 'h5py', update_status=update_status)
        names = ', '.join(missing)
        if update_status:
            bootstrap_status(P, 'preparing', f'Preparing missing dataset caches: {names}.', pid=os.getpid())
        print(f'Preparing missing dataset caches: {names}; reusing existing caches and source files.', flush=True)
        env = {**os.environ, 'MAX_HOME': str(P.home), 'MAX_RUNS': str(P.runs), 'MAX_DATA': str(P.data)}
        command = [str(P.python) if P.python.exists() else sys.executable, '-m', 'depthModelMax.v4.cli',
                   '--runs', str(P.runs), 'prepare', '--datasets', ','.join(missing),
                   '--max-download-gb', str(ccfg.max_download_gb)]
        result = subprocess.run(command, env=env, cwd=str(Path(__file__).resolve().parents[2]), check=False)
        if result.returncode != 0:
            raise RuntimeError('dataset preparation failed; see startup output for details')
        still_missing = [f'{name}/{split}' for name in configured for split in required[name]
                         if not split_ready(P.data / name / split)[0]]
        if still_missing:
            raise RuntimeError(f'dataset preparation did not produce all required caches (possibly budget-limited): {still_missing}')
        print('All configured dataset caches are ready for the preflight audit.', flush=True)
    finally:
        lock.release()


def start(P: Paths) -> int:
    """Start exactly one detached bootstrap; never start the campaign without a passing preflight."""
    if sys.platform != 'linux':
        print('V4 training requires Linux; refusing to start on this machine.')
        return 2
    from . import scheduler
    if scheduler.supervisor_alive(P):
        print('V4 is already running. Monitor it with ./scripts/monitor_v4.sh')
        return 0
    state = read_json(P.campaign, {}) or {}
    if P.campaign.exists() and not state:
        print('Campaign state is unreadable; inspect it before restarting.')
        return 2
    if state.get('phase') in ('complete', 'done'):
        print(f'V4 is already complete. Report: {P.report}')
        return 0
    if state.get('phase') in ('failed', 'incomplete', 'aborted'):
        print(f'V4 is {state["phase"]}: {state.get("abort_reason")}. Inspect the saved state before restarting.')
        return 3
    lock = FileLock(bootstrap_lock(P))
    if not lock.acquire():
        print('V4 startup is already running. Monitor it with ./scripts/monitor_v4.sh')
        return 0
    try:
        # Recheck after taking the startup lock so concurrent invocations cannot both launch a campaign.
        if scheduler.supervisor_alive(P):
            print('V4 is already running. Monitor it with ./scripts/monitor_v4.sh')
            return 0
        bootstrap_status(P, 'starting', 'Starting detached preflight and campaign launcher.')
        fd = lock.f.fileno()
        env = {**os.environ, 'MAX_RUNS': str(P.runs), 'MAX_HOME': str(P.home), 'HF_HOME': str(P.hf),
               'TORCH_HOME': str(P.torch_home), 'PYTHONUNBUFFERED': '1', 'HF_HUB_OFFLINE': '1',
               'TRANSFORMERS_OFFLINE': '1', 'V4_BOOTSTRAP_LOCK_FD': str(fd)}
        root = str(Path(__file__).resolve().parents[2])
        env['PYTHONPATH'] = root + os.pathsep + env.get('PYTHONPATH', '')
        with (P.state / 'bootstrap.log').open('ab') as log:
            proc = subprocess.Popen([str(P.python) if P.python.exists() else sys.executable, '-m',
                                     'depthModelMax.v4.launch', '_bootstrap'], stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, cwd=root, env=env,
                                    start_new_session=True, pass_fds=(fd,))
        print(f'V4 startup was requested in the background (pid {proc.pid}).')
        print('It will run preflight if needed, then start training only if all checks pass.')
        print('Monitor it with ./scripts/monitor_v4.sh')
        return 0
    except Exception as error:
        bootstrap_status(P, 'failed', f'Could not start launcher: {type(error).__name__}: {error}')
        print(f'Could not start V4: {error}', file=sys.stderr)
        return 1
    finally:
        # The child inherited this open file description; closing our copy leaves its lock held.
        lock.release()


def bootstrap(P: Paths) -> int:
    """Run in a detached session while holding the startup lock inherited from start()."""
    if sys.platform != 'linux':
        print('V4 startup requires Linux.', file=sys.stderr)
        return 2
    raw_fd = os.environ.get('V4_BOOTSTRAP_LOCK_FD', '')
    if not raw_fd.isdigit():
        print('Missing inherited startup lock; use ./scripts/train_v4.sh.', file=sys.stderr)
        return 2
    fd = int(raw_fd)
    try:
        actual = os.fstat(fd)
        expected = bootstrap_lock(P).stat()
        if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
            raise RuntimeError('inherited startup lock does not match the campaign')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from . import cli, gpu, preflight, scheduler
        state = read_json(P.campaign, {}) or {}
        if scheduler.supervisor_alive(P):
            bootstrap_status(P, 'running', 'Campaign supervisor is already running.')
            return 0
        ccfg = C.campaign_from_dict(state['campaign']) if state else C.CampaignConfig()
        bootstrap_status(P, 'checking', 'Checking the saved preflight and campaign configuration.', pid=os.getpid())
        result = preflight.valid(P, ccfg)
        if not result['ok']:
            print(f'Preflight required: {result["why"]}', flush=True)
            bootstrap_status(P, 'checking', 'Checking the existing MoGe source and required packages.', pid=os.getpid())
            prepare_required_source(P, ccfg)
            prepare_runtime_imports(P)
            prepare_required_models(P, ccfg)
            prepare_required_datasets(P, ccfg)
            bootstrap_status(P, 'checking', 'Checking GPU availability before preflight.', pid=os.getpid())
            devices = gpu.snapshot(ccfg.gpus)
            unavailable = {i: devices.get(i, {}).get('reason', 'GPU observation missing') for i in ccfg.gpus
                           if devices.get(i, {}).get('status') != 'free'}
            if unavailable:
                raise RuntimeError(f'Full preflight requires the configured GPUs to be free: {unavailable}')
            chosen = ccfg.gpus[0]
            os.environ.update({'MAX_GPU_IDS': str(chosen), 'CUDA_VISIBLE_DEVICES': str(chosen), 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'})
            os.environ.pop('MAX_GPU_UUIDS', None)
            retried_modules = set()
            while True:
                bootstrap_status(P, 'preflight', f'Running required preflight on GPU {chosen}.', pid=os.getpid())
                checked = preflight.run(P)
                if checked.get('passed'):
                    break
                missing = set()
                for row in checked.get('checks', []):
                    if row.get('critical') and row.get('status') == 'fail':
                        match = re.search(r"ModuleNotFoundError: No module named ['\"]([^'\"]+)['\"]", str(row.get('detail', '')))
                        if match and match.group(1).split('.')[0] in RUNTIME_PACKAGES:
                            missing.add(match.group(1))
                missing -= retried_modules
                if not missing:
                    break
                for module in sorted(missing):
                    install_missing_runtime(P, module)
                    retried_modules.add(module)
                print('Retrying the complete preflight after installing missing runtime dependencies.', flush=True)
            if not checked.get('passed'):
                failed = [f'{r["name"]}: {r.get("detail", "")}' for r in checked.get('checks', [])
                          if r.get('critical') and r.get('status') == 'fail']
                skipped = sum(r.get('critical') and r.get('status') != 'pass' and r.get('status') != 'fail'
                              for r in checked.get('checks', []))
                raise RuntimeError(f'Preflight failed: {"; ".join(failed) or "no passing result"}. '
                                   f'{skipped} checks could not run. See {P.state / "preflight.json"}')
        bootstrap_status(P, 'launching', 'Preflight passed; starting the detached campaign.', pid=os.getpid())
        args = cli.parser().parse_args(['--runs', str(P.runs), 'run'])
        code = cli.cmd_run(args)
        if code != 0:
            raise RuntimeError(f'Campaign launcher returned exit code {code}; see bootstrap.log')
        bootstrap_status(P, 'running', 'Campaign launch completed; see campaign status and report.')
        return 0
    except Exception as error:
        message = f'{type(error).__name__}: {error}'
        print(message, file=sys.stderr, flush=True)
        bootstrap_status(P, 'failed', message)
        return 1
    finally:
        os.close(fd)


def status_text(P: Paths) -> str:
    """Render startup and campaign state without importing a model or modifying any files."""
    lines = ['DepthModelMax V4', '']
    boot = read_json(P.state / 'bootstrap.json', {}) or {}
    starting = lock_is_held(bootstrap_lock(P))
    campaign = read_json(P.campaign, {}) or {}
    if P.campaign.exists() and not campaign:
        lines.append(f'CAMPAIGN STATE UNREADABLE: {P.campaign}')
    if starting:
        lines.append(f'Startup: {boot.get("phase", "starting")} — {boot.get("message", "initializing")}')
    elif boot.get('phase') == 'failed':
        lines.append(f'STARTUP FAILED: {boot.get("message", "see log")}')
    elif boot.get('phase') in ('starting', 'checking', 'preparing', 'preflight', 'launching'):
        lines.append(f'STARTUP STOPPED during {boot["phase"]}; inspect the startup log before restarting.')
    elif not campaign:
        lines.append('No campaign running. Start it with ./scripts/train_v4.sh')
    if campaign:
        running = lock_is_held(P.lock)
        lines.append(f'Campaign: {campaign.get("phase", "unknown")} | supervisor: {"running" if running else "not running"}')
        if campaign.get('deadline_ts'):
            lines.append(f'Wall-clock budget remaining: {max(0, (campaign["deadline_ts"] - time.time()) / 3600):.2f} h')
        for index, info in campaign.get('gpus', {}).items():
            lines.append(f'GPU {index}: {info.get("job") or "idle"}')
        jobs = campaign.get('jobs', {})
        lines.append('Jobs: ' + ', '.join(f'{status}={sum(j.get("state") == status for j in jobs.values())}'
                                          for status in ('running', 'queued', 'done', 'failed', 'skipped', 'cancelled')))
        if campaign.get('abort_reason'):
            lines.append(f'Reason: {campaign["abort_reason"]}')
        if campaign.get('selection'):
            sel = campaign['selection']
            lines.append(f'Winners: accuracy={sel.get("accuracy")} efficiency={sel.get("efficiency")}')
        lines.append(f'Report: {P.report}')
    if starting or boot.get('phase') in ('failed', 'starting', 'checking', 'preparing', 'preflight', 'launching'):
        tail = tail_text(P.state / 'bootstrap.log', lines=10)
        if tail:
            lines.extend(['', 'Recent startup output:', *tail])
    return '\n'.join(lines)


def monitor(P: Paths, once: bool = False) -> int:
    if once or not sys.stdout.isatty():
        print(status_text(P))
        return 0
    try:
        while True:
            print('\033[H\033[2J' + status_text(P) + '\n\nCtrl-C closes the monitor; training keeps running.', flush=True)
            time.sleep(5)
    except KeyboardInterrupt:
        return 0


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start', '_bootstrap', 'monitor'))
    parser.add_argument('--once', action='store_true', help='print one monitoring snapshot')
    args = parser.parse_args(argv[1:argc])
    P = Paths()
    if args.action == 'start':
        return start(P)
    if args.action == '_bootstrap':
        return bootstrap(P)
    return monitor(P, args.once)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
