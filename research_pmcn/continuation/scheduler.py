"""Single-worker checkpoint-resuming scheduler for the CPU campaign."""

import argparse
import fcntl
import json
import signal
import subprocess
import sys
import time

from .resources import guard_thermal
from .run import RUNS, append_event, check, save

STAGES = {
    'H08': ('invariance', ()),
    'H10': ('reprojection', ('--steps','420')),
    'H09': ('adversarial', ('--confirmation','--steps','850','--warmup','180',
                            '--seeds','271','883','2026','--width','40','--seconds','2400')),
    'H11': ('mediation', ()),
    'H12': ('preferences', ()),
    'H13': ('camera_bridge', ()),
    'H14': ('confirm_camera', ()),
    'H15': ('real_selection', ()),
    'H16': ('next.virtual_camera', ('--stage','H16')),
    'H18': ('next.calibrated_new', ()),
    'H17': ('next.paired_train', ()),
    'H19': ('next.registered_mediation', ()),
    'H20': ('next.virtual_camera', ('--stage','H20')),
    'H21': ('next.decoder_adapt', ('--stage','H21','--steps','4','--seconds','600')),
    'H22': ('next.calibrated_new', ('--cohort','tum')),
    'H23': ('next.decoder_adapt', ()),
    'H24': ('next.virtual_camera', ('--stage','H24')),
    'H25': ('next.registered_mediation', ('--arch','l','--frame-limit','1')),
    'H26': ('next.focal_transfer', ()),
    'H27': ('next.replay_decoder', ()),
    'H28': ('next.rotation_adapt', ('--stage','H28','--steps','4','--seconds','750')),
    'H29': ('next.rotation_adapt', ()),
    'H30': ('next.context_mediation', ()),
    'H31': ('next.rotation_replay', ()),
    'H32': ('next.offaxis', ()),
    'H33': ('next.offaxis', ('--stage','H33')),
    'H34': ('next.ray_learning', ('--stage','H34','--steps','5')),
    'H35': ('next.ray_learning', ()),
    'H36': ('next.replay_rays', ()),
    'H37': ('next.compute_actions', ()),
    'H38': ('next.compute_policy', ()),
    'H39': ('next.line_optics', ()),
    'H40': ('next.translation_gauge', ()),
    'H41': ('next.indoor_confirmation', ()),
    'H42': ('next.scale_votes', ('--stage','H42','--steps','5')),
    'H43': ('next.scale_votes', ()),
    'H44': ('next.large_receiver', ()),
    'H45': ('next.scale_confirmation', ()),
    'H46': ('next.close_range_actions', ()),
    'H47': ('next.scale_uncertainty', ()),
    'H48': ('next.ray_runtime', ()),
    'H49': ('next.exposure_ensemble', ()),
    'H50': ('next.metric_objectives', ('--stage','H50','--steps','4')),
    'H51': ('next.metric_objectives', ()),
    'H52': ('next.metric_replay', ()),
    'H53': ('next.outdoor_confirmation', ()),
    'H54': ('next.resolution_mediation', ()),
    'H55': ('next.material_confirmation', ()),
    'H56': ('next.axial_capacity', ()),
    'H57': ('next.raster_invariance', ()),
    'H58': ('next.affine_adapt', ('--stage','H58','--steps','5')),
    'H59': ('next.affine_adapt', ()),
    'H60': ('next.affine_replay', ()),
    'H61': ('next.calibration_extension', ()),
    'H62': ('next.cross_receiver', ()),
    'H63': ('next.dense_curriculum', ('--stage','H63','--steps','5')),
    'H64': ('next.dense_curriculum', ()),
    'H65': ('next.dense_replay', ()),
    'H66': ('next.cross_receiver_runtime', ()),
    'H67': ('next.optical_reliability', ()),
    'H68': ('next.optical_reliability', ('--stage','H68')),
}
STOP_SIGNALS = (signal.SIGTERM,signal.SIGINT)


def command(module, args=()):
    return [sys.executable,'-u','-m',f'research_pmcn.continuation.{module}',*args]


def complete(stage):
    paths = sorted(RUNS.glob(f'{stage}-*/done.json'), key=lambda p:p.stat().st_mtime, reverse=True)
    for path in paths:
        manifest = json.loads(path.read_text())
        if manifest.get('status') == 'completed' and manifest.get('stage') == stage:
            return path
    return None


def watch_previous(stage, state, max_seconds=2200):
    # Read-only handoff to an already running experiment. Avoid concurrent
    # train/inference processes even when their individual budgets would fit.
    start = time.monotonic()
    log = RUNS/f'{stage}.log'
    while complete(stage) is None:
        state.update(status='waiting_for_active_stage',active=stage,last_check=time.time())
        save(RUNS/'queue_state.json',state)
        if log.is_file():
            age = time.time()-log.stat().st_mtime
            tail = log.read_text()[-1600:]
            if 'Traceback' in tail or age > 360:
                return False
        if time.monotonic()-start > max_seconds:
            return False
        time.sleep(12)
    return True


def withstand(deadline, state):
    for pause in range(3):
        try:
            check(deadline)
            guard_thermal()
            return True
        except MemoryError as error:
            state.update(status='cooldown',detail=str(error),last_check=time.time())
            save(RUNS/'queue_state.json',state)
            time.sleep(45)
    return False


def stop_child(proc,*_):
    if proc.poll() is None:
        proc.terminate()


def launch(stage, state, deadline):
    module,args = STAGES[stage]
    if complete(stage) is not None:
        return 'already_completed'
    if stage=='H36' and complete('H35') is None:
        return 'awaiting_camera_training'
    if stage=='H38' and complete('H37') is None:
        return 'awaiting_action_panel'
    if stage=='H45' and complete('H43') is None:
        return 'awaiting_scale_training'
    if stage=='H47' and complete('H45') is None:
        return 'awaiting_scale_replay'
    if stage in ('H52', 'H55', 'H57') and complete('H51') is None:
        return 'awaiting_metric_training'
    if stage=='H60' and complete('H59') is None:
        return 'awaiting_affine_training'
    if stage=='H65' and complete('H64') is None:
        return 'awaiting_dense_training'
    if stage=='H68' and complete('H67') is None:
        return 'awaiting_optical_reliability_features'
    if stage == 'H23':
        from hashlib import sha256
        from .next.decoder_adapt import source_identity

        digest = sha256(json.dumps(source_identity(), sort_keys=True).encode()).hexdigest()[:16]
        pilot = RUNS/f'H21-{digest}-mps-4'/'done.json'
        if not pilot.is_file() or json.loads(pilot.read_text()).get('status') != 'completed':
            return 'blocked_by_decoder_pilot'
    failures = 0
    # A worker can request a fresh process after a completed frame batch.
    # Only unproductive resource exits consume the retry budget.
    attempts={'H37':170,'H44':60,'H49':68,'H62':140,'H67':140}.get(stage,47)
    for attempt in range(1,attempts+1):
        if not withstand(deadline,state):
            return 'blocked_by_host_pressure'
        log = RUNS/f'{stage}.queue.log'
        state.update(status='running',active=stage,attempt=attempt,last_check=time.time(),log=str(log))
        save(RUNS/'queue_state.json',state)
        offset = log.stat().st_size if log.exists() else 0
        with log.open('a') as stream:
            stream.write(f'\n{stage} attempt {attempt} at {time.time()}\n')
            stream.flush()
            process = subprocess.Popen(command(module,args),stdout=stream,stderr=subprocess.STDOUT)
            prior = {sig:signal.signal(sig,lambda *arg:stop_child(process,*arg)) for sig in STOP_SIGNALS}
            try:
                result = process.wait()
            finally:
                for sig, handler in prior.items():
                    signal.signal(sig,handler)
        state['last_exit'] = result
        if result == 0 and complete(stage) is not None:
            return 'completed'
        if result == 75:
            state.update(status='resuming_checkpoint',detail='Completed an atomic frame batch',
                         last_check=time.time())
            save(RUNS/'queue_state.json',state)
            continue
        if result == 76:
            return 'yielded_to_external_campaign'
        with log.open('rb') as stream:
            stream.seek(offset)
            end = stream.read()[-4000:].decode(errors='replace')
        if result < 0:
            return 'interrupted'
        if 'MemoryError' not in end:
            return 'failed_with_log'
        failures += 1
        if failures >= 3:
            return 'blocked_by_host_pressure'
        state.update(status='cooldown',detail='Worker checkpoint retained after a resource stop',
                     last_check=time.time())
        save(RUNS/'queue_state.json',state)
        time.sleep(45)
    return 'blocked_by_host_pressure'


def main(argc: int,*argv: str)->int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--after',choices=tuple(STAGES))
    p.add_argument('--steps',nargs='+',choices=tuple(STAGES),default=['H16','H18','H17'])
    p.add_argument('--seconds',type=int,default=5400)
    p.add_argument('--wait-turn',action='store_true')
    cfg = p.parse_args(argv[1:])
    lock_path = RUNS/'.queue.lock'
    lock_path.touch(exist_ok=True)
    with lock_path.open('r+') as lock:
        if cfg.wait_turn:
            # Wait on the operating-system lock without starting another
            # numerical worker or replacing the active queue's status file.
            fcntl.flock(lock,fcntl.LOCK_EX)
        else:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state = dict(pid=__import__('os').getpid(),status='starting',active=None,stages=cfg.steps,
                     completed={},started=time.time())
        save(RUNS/'queue_state.json',state)
        if cfg.after and not watch_previous(cfg.after,state):
            state.update(status='handoff_unverified',active=cfg.after,last_check=time.time())
            save(RUNS/'queue_state.json',state)
            return 1
        deadline = time.monotonic()+cfg.seconds
        for step in cfg.steps:
            state['completed'][step] = launch(step,state,deadline)
            report=subprocess.run(command('summarize'),check=False)
            state['summary_exit']=report.returncode
            append_event(dict(event='queue_stage_exit',stage=step,status=state['completed'][step],
                              summary_exit=report.returncode,epoch_s=time.time()))
            save(RUNS/'queue_state.json',state)
            if state['completed'][step] in ('interrupted','yielded_to_external_campaign'):
                break
        state.update(status='idle',active=None,last_check=time.time())
        save(RUNS/'queue_state.json',state)
        return int(any(x not in ('completed','already_completed') for x in state['completed'].values()))


if __name__=='__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
