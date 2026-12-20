# Instructions for future sessions

Before running Python commands, activate the shared environment:

```sh
source /Users/Shared/Code/Globals/globalEnv/bin/activate
```

For new Python main files, use this entry-point template:

```python
def main(argc: int, *argv: str) -> int:
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
```

## V4 remote training: session lessons

The user operates the GPU machine over SSH and needs to start work and leave. In a December 2026 session, advice to run a foreground preflight made them wait at the terminal through lengthy dataset downloads and preparation. Do not repeat that mistake.

- Treat an SSH-disconnect-safe, single-command workflow as a core requirement: detach the entire setup, data preparation, preflight, and campaign sequence before long work starts. Start training only after the required preflight passes; a failed preflight must stop and remain visible. Never bypass correctness checks to achieve convenience.
- Provide a separate monitor that clearly shows the current phase, meaningful progress, latest output, and failures. Explain how to reconnect and inspect the result. Reuse existing environments, datasets, and checkpoints; prepare only what's missing and do not silently replace user data or interfere with other GPU workloads.
- When recommending commands, verify their actual behavior. Explicitly distinguish foreground commands from detached ones and warn before suggesting any long-running foreground command. Do not imply an already-running foreground process will survive SSH logout. Do not start a second preflight alongside one already running or interrupt one without authorization.
- The V4 default launcher is intended to detach setup and preflight and start the campaign only on success. The explicit `preflight` command runs in the foreground. Check the current implementation before making promises or recommending a workflow.
- The MacBook is for editing and lightweight, explicitly selected tests only. Do not initialize or run models, training, GPU tests, dataset processing, large installs, or downloads there. Lambda validation is necessary before claiming campaign readiness. Keep V2 and V3 untouched unless the user explicitly requests changes.
- Keep the solution practical and scoped. Do not prolong deployment with repeated reviews, unrelated features, or unnecessary new gates. Communicate concrete blockers and progress plainly, and take responsibility for recommendations that inconvenience the user.
