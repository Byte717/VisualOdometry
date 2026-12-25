export const meta = {
  name: 'a1-diagnose',
  description: 'A1: find the cause of every DIFFERS row (open reading of code and NUMBERS), and a second blind try on recoverable CANNOT rows',
  phases: [
    { title: 'Diagnose', detail: 'one diagnostician per group of DIFFERS rows' },
    { title: 'Second chance', detail: 'blind replicator for CANNOT rows whose raw data may exist' },
  ],
}
const R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry'
const A1 = R + '/research_autonomy/audits/A1_replication'
const NUMV = { type: ['number', 'null'] }
const DIAG = {
  type: 'object',
  properties: {
    group: { type: 'string' },
    rows: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          id: { type: 'string' },
          source_value: { type: 'string' },
          source_where: { type: 'string' },
          source_method: { type: 'string' },
          cause: { type: 'string', enum: ['PAPER_TRANSCRIPTION', 'SOURCE_METHOD_DIFFERS_FROM_PAPER', 'AMBIGUOUS_TEXT', 'REPLICATOR_ERROR', 'SOURCE_ERROR', 'REDRAW_NOISE', 'DATA_DIFFERS', 'UNRESOLVED'] },
          explanation: { type: 'string' },
          verification: { type: 'string' },
          verified_value: NUMV,
          correction: { type: 'string' },
          matters: { type: 'string' },
        },
        required: ['id', 'source_value', 'source_where', 'source_method', 'cause', 'explanation', 'verification', 'correction', 'matters'],
      },
    },
    notes: { type: 'string' },
  },
  required: ['group', 'rows', 'notes'],
}
const diagPrompt = (g) => `You are a DIAGNOSTICIAN in audit A1, a blind replication of every number in paper draft 10 (${R}/research_autonomy/reports/PAPER_DRAFT.md; monocular metric depth). The blind comparison is finished and frozen; its classes will not change. Your job: for each row below that the blind comparison classed DIFFERS, find the cause of the difference.

Rows: the ${g.n} rows in ${A1}/diagnose/inputs/${g.group}.json (ids ${g.ids.join(', ')}). Each gives the printed value, the blind recomputed value, which fields failed and the tolerance. Background: ${A1}/LIST.md ('Tolerances'), ${A1}/LIST.json (row descriptions), the replicator's return ${A1}/returns/<task>/recomputed.json and its scripts and NOTES.md in ${A1}/recompute/<task>/ (tasks: ${g.tasks.join(', ')}).

You MAY now read anything in the repository, including research_autonomy/reports/NUMBERS.md, research_autonomy/code/ (paper_numbers*.py and their *.out.txt, x12/*), experiment RESULT/judge/out files, DECISIONS.md. The paper's HTML comment next to each number names its source (N-rows of NUMBERS.md, 'PN' = code/paper_numbers.out.txt, 'PN2' = paper_numbers_2.out.txt, 'PN3' = paper_numbers_3.out.txt, 'ND'/'ND2' = code/x12/e28_without_diode*.out.txt, or a file). Write only under ${A1}/diagnose/${g.group}/ (create it). Never edit anything else; no git add or commit. CPU only: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I ; small jobs; no GPU; no internet.

For each row determine:
1. source_value and source_where: the value the project's own source gives (NUMBERS.md row, out.txt line, program output), with file:line.
2. source_method: how the source computed it (read its code), in one or two sentences.
3. cause, one of: PAPER_TRANSCRIPTION (the paper prints a value that differs from its own source: typo, stale value, wrong rounding); SOURCE_METHOD_DIFFERS_FROM_PAPER (the source computes something other than what the paper's text says, so the text is wrong or incomplete); AMBIGUOUS_TEXT (the text admits both the source's and the replicator's reading; neither is wrong); REPLICATOR_ERROR (the replicator misread the data or method or had a bug; paper and source are right); SOURCE_ERROR (the source program has a bug, so the printed value is wrong); REDRAW_NOISE (only interval ends differ, explained by bootstrap noise or the number of draws); DATA_DIFFERS (the source used other data than the stored raw file); UNRESOLVED.
4. verification: what you ran to confirm (for example: recomputed with the source's method from the raw file and got X; or ran the replicator's script with the bug fixed and got Y). Prefer running a check over arguing. Give verified_value if you computed one.
5. correction: if the paper should change, the exact replacement (old text -> new text, quoting the paper) or the method sentence to add; else ''.
6. matters: does it change any verdict or claim of the paper? yes/no and one line.
Be adversarial in both directions: do not assume the paper is right, and do not assume the replicator is right. Also write ${A1}/diagnose/${g.group}/DIAGNOSIS.md with the same content in prose.`

const NUM = {
  type: 'object',
  properties: {
    items: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          id: { type: 'string' }, status: { type: 'string', enum: ['computed', 'cannot'] },
          point: NUMV, lo: NUMV, hi: NUMV, lo_sd: NUMV, hi_sd: NUMV, exact_interval: { type: 'boolean' },
          n_seeds: { type: ['integer', 'null'] }, B: { type: ['integer', 'null'] },
          method: { type: 'string' }, ambiguity: { type: 'string' }, cannot_reason: { type: 'string' },
        },
        required: ['id', 'status', 'point', 'method', 'ambiguity', 'cannot_reason'],
      },
    },
    files_read: { type: 'array', items: { type: 'string' } },
    notes: { type: 'string' },
  },
  required: ['items', 'files_read', 'notes'],
}
const secondPrompt = `You are a SECOND-CHANCE BLIND REPLICATOR in audit A1 (blind replication of every number in paper draft 10, ${R}/research_autonomy/reports/PAPER_DRAFT.md). A first replicator could not recompute the rows below. Try again from raw stored data and the paper's stated method only.

Rows (see ${A1}/LIST.json for descriptions, ${A1}/LIST.md for 'Tolerances' and 'Blindness'): ${args.second.join(', ')}.
Pointers: (a) L327.2, L327.3 (279 looks at the judging half, 147 by a second agent): the per-look log experiments/R3_explore/judge_log.jsonl is a RAW per-look record and you MAY read it (its name contains 'judge' but it is not a result file); its README in that folder is allowed. (b) L590.8, L590.w3, L592.4 (TUM-Ref: our runs on cut photos against the published errors of [1]; the average of four on uncut vs cut photos): look for raw per-photo records on this Mac and on iLab (read-only: 'ilab run ilab1 "COMMAND"' and 'ilab get REMOTE LOCAL'; the login is open; the TUM-Ref per-photo published files of the DIMED benchmark and our TUM-Ref runs may be under the iLab home or /common/users; list before you copy; copy only small per-photo files). (c) L356.1, L356.2, L356.4, L356.w2 (FIORD views 8-10 px off; Table 1 gain without them): experiments/R2/PANEL.md was written before the score and names side analysis 3; you MAY read only the part of PANEL.md that identifies the four views, not any result in it; per-photo records in experiments/R2/gate1_records/fiord.jsonl.gz. (d) L478.2 (.0469: the constant at MoGe-2's normal setting): look for raw per-place errors of MoGe-2 at its normal setting at the 165 stop places (results/, iLab).
Blindness rules otherwise as in LIST.md: do NOT open reports/NUMBERS.md, research_autonomy/code/, any *.out.txt, any repository *.py, RESULT/RULING/verdict/summary files, DECISIONS.md, or other replicators' folders. Log every file you open in files_read.
Compute rules: CPU only (OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I), small jobs; intervals with >=10 seeds x B=1000 (mean as lo/hi, SD as lo_sd/hi_sd); return values in the printed unit and sign; 'cannot' with a precise reason if still impossible. Write only under ${A1}/recompute/second_chance/ ; also write your return as recomputed.json there. No git.`

phase('Diagnose')
const diag = parallel(args.groups.map((g) => () => agent(diagPrompt(g), { label: `diagnose ${g.group}`, phase: 'Diagnose', schema: DIAG })))
phase('Second chance')
const sec = agent(secondPrompt, { label: 'second chance', phase: 'Second chance', schema: NUM })
const [d, s] = await Promise.all([diag, sec])
return { diagnoses: d.map((x, i) => ({ group: args.groups[i].group, result: x })), second: s }
