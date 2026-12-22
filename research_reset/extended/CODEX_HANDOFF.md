# Shared numerical slot

The extended program and PMCN use `research_pmcn/continuation/runs/.queue.lock`. Do not unlink it. E006 ran after H53; E013 and E015 acquired the same lock for their bounded jobs and released it on completion. No extended numerical process is active.

The replacement E020/E021 scheduler, the E030 worker and the E028 follow-up scheduler all exited successfully. The [architecture queue](experiments/architecture_queue.json) and [follow-up receipts](experiments/E028/queue.json) show that none advanced to natural-image fitting. E034 completed one bounded short MPS run using the shared lock after the last observed PMCN scheduler completed H67/H68.

E036–E056 finished, including E053's four matched MPS surface-decoder fits and the CPU-only E054–E056 follow-ups. The extended program has released the device slot. E055 freezes broader existing fitting roles without opening confirmation or final inputs.
