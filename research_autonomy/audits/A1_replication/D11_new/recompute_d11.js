export const meta = {
  name: 'd11-blind-recompute',
  description: 'D11_new: blind recomputation of the numbers new in draft 11 from raw files, plus the positive-control planter',
  phases: [
    { title: 'Plant', detail: 'positive control: 3 altered values in a copy of the list, key sealed' },
    { title: 'Recompute', detail: 'one blind replicator per group of rows' },
  ],
}
const R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry'
const A1 = R + '/research_autonomy/audits/A1_replication/D11_new'
const NUMV = { type: ['number', 'null'] }
const SCHEMA = {
  type: 'object',
  properties: {
    group: { type: 'string' },
    task: { type: 'string' },
    items: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          id: { type: 'string' },
          status: { type: 'string', enum: ['computed', 'cannot'] },
          point: NUMV, lo: NUMV, hi: NUMV, lo_sd: NUMV, hi_sd: NUMV,
          exact_interval: { type: 'boolean' },
          lo_alts: { type: 'object' }, hi_alts: { type: 'object' },
          n_seeds: { type: ['integer', 'null'] }, B: { type: ['integer', 'null'] },
          method: { type: 'string' },
          ambiguity: { type: 'string' },
          cannot_reason: { type: 'string' },
          alternatives: { type: 'array', items: { type: 'object', properties: { label: { type: 'string' }, point: NUMV, lo: NUMV, hi: NUMV }, required: ['label'] } },
          note: { type: 'string' },
        },
        required: ['id', 'status', 'point', 'method', 'ambiguity', 'cannot_reason'],
      },
    },
    files_read: { type: 'array', items: { type: 'string' } },
    ambiguities: { type: 'array', items: { type: 'string' } },
    notes: { type: 'string' },
  },
  required: ['group', 'items', 'files_read', 'ambiguities', 'notes'],
}
const lines = (g) => g.lines.map((r) => (r[0] === r[1] ? `${r[0]}` : `${r[0]}-${r[1]}`)).join(', ')
const prompt = (g) => `You are a BLIND REPLICATOR in audit D11_new (the numbers new in paper draft 11; monocular metric depth; repository ${R}, branch research/autonomy). Token-efficient: one reviewer by default; read digests and targeted lines; short return values. If the permission system or auto mode blocks an action, do not do the same thing another way: stop and report it (team_lead/RULES.md §12). Never write the cluster login name: pipe remote output through sed -E 's/\\bva[0-9]{3}\\b/$USER/g' and write paths as /common/users/$USER (RULES §11). Your job: recompute, from raw stored data and the paper's own stated method only, every row of the frozen list assigned to your group, and return the recomputed values. Another program compares them with the printed values later; you do not judge agreement.

Task ${g.task} (list group ${g.group}): ${g.title}. Your rows: the ${g.n} ids listed under the key "${g.task}" in ${A1}/recompute/TASKS.json; their content is in ${A1}/LIST_D11NEW.json (fields: id, line, kind, point/lo/hi as printed, desc, dup_of, note, about, bound). Rows of the same list group that are not in your id list belong to another replicator; ignore them. Read the paper ${A1}/PAPER_d11b.md (draft 11 at commit 0c1aa34; line numbers refer to it): section 3 (lines 67-125: size error e, places, gain, intervals, lines, c, c_place, cut, pooled error), S5 'Intervals' (line 518), the lines of your group: ${lines(g)}, and the lines of each of your rows (field 'line'), plus anything they refer to. Also read ${A1}/../LIST.md, sections 'Tolerances' and 'Blindness' (they apply here).

Data hints: ${g.data} Paths are relative to ${R}/research_autonomy unless absolute.

BLINDNESS RULES (hard):
- Do NOT open: research_autonomy/reports/NUMBERS.md; anything under research_autonomy/code/; any *.out.txt; any *.py file of the repository; any file whose name contains RESULT, RULING, judge, verdict, SUMMARY, summary, recount, numbers, audit, table.txt, words; gate1*.json, gate2*.json unless you have checked (head/structure only) that it is per-unit raw data with no aggregates; LINES_RESULT.md, CLAIM2_RULING.md, FINAL_REPORT.md, PANEL.md, DECISIONS.md, CURRENT_STATE.md, COLLECTIVE_KNOWLEDGE.md, team_lead/, PROJECT_CONTEXT/ beyond README/RULES. Do not grep the repository for printed values. Do not read other replicators' folders under ${A1}/recompute/, and do not read A1's own recomputations (../recompute, ../returns, ../I2_twin, ../COMPARE*).
- You MAY open: the paper; LIST.json/LIST.md; raw per-unit data files (per photo, per place, per pair, per answer, per draw); README files that describe a data format; SPEC/PROTOCOL/RULES/PLAN files written before a run, only to learn a method detail the paper leaves out (then say so in 'ambiguity').
- Record every file you opened in files_read.
- If a needed raw file is not in the checkout, you may read it from iLab with 'ilab get' / 'ilab run' (login is open; read-only; no GPU jobs). No internet. No downloads.

COMPUTE RULES:
- CPU only. Prefix every python call with: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I . Keep jobs small: precompute place-level aggregates, vectorise the bootstrap, one heavy process at a time, nothing that runs longer than ~10 minutes.
- Write your scripts and outputs ONLY under ${A1}/recompute/${g.task}/ (create it). Never edit anything else. No git add or commit.
- Definitions from the paper unless a row says otherwise: e per photo is stored (median over pixels of ln(pred/true)); |e| averaged with photos equal within a place, places equal within a set, sets equal; gain % = 100*(1 - M_model/M_ref); 95% intervals by redrawing whole places with replacement within each set (stratified by set), percentile method, applying the same draw to every model in a comparison. Check that the stored place labels give the place counts of Table 4 and say if not. Where S5 says photos of NYUv2/DDAD count as their own places, do that for those rows.
- Interval ends: run at least 10 independent seeds with B = 1000 draws each; report the mean over seeds as lo/hi and the standard deviation over seeds as lo_sd/hi_sd, with n_seeds and B. For intervals the paper calls exact (all possible draws; sets with ten places or fewer), enumerate all draws, set exact_interval=true, and give lo_alts/hi_alts as {"linear":..,"lower":..,"higher":..,"nearest":..,"midpoint":..} (numpy percentile methods); put your primary choice in lo/hi.
- Primary reading: decide your reading of the method for each row from the paper text BEFORE you look at how close you are to the printed value, and report that reading's values as point/lo/hi. If the text is ambiguous, write the ambiguity in 'ambiguity' (and in the top-level 'ambiguities' list) and you may add 'alternatives' (other readings with their values). Alternatives never replace the primary value. Never tune a reading to hit a printed value.
- Return each value in the same unit and sign convention as printed in that row (% with the printed sign, ln units, counts, pixels).
- Do every row of your group, including rows that repeat another row (dup_of); reuse your own computation.
- If a row cannot be recomputed from raw stored files, return status 'cannot' with a precise cannot_reason (what is missing, where you looked). Do not guess values. Never copy a printed value as your result.
- For rows of kind A (arithmetic), compute from the numbers the paper states.

Finally, also write your return value as JSON to ${A1}/recompute/${g.task}/recomputed.json and a short ${A1}/recompute/${g.task}/NOTES.md (method, readings, ambiguities, files read).`

const PLANT_SCHEMA = { type: 'object', properties: { planted_list_sha256: { type: 'string' }, key_sha256: { type: 'string' }, n_rows: { type: 'integer' }, note: { type: 'string' } }, required: ['planted_list_sha256', 'key_sha256', 'n_rows', 'note'] }
const plantPrompt = `You are the POSITIVE-CONTROL PLANTER of audit A1. Read ${A1}/../LIST.md (section 'Tolerances' and 'Positive control') and ${A1}/LIST_D11NEW.json.
Make a copy of LIST_D11NEW.json at ${A1}/control/LIST_PLANTED.json (create the folder) that is identical except that exactly 3 rows have ONE printed value altered (the field 'point', 'lo' or 'hi' of that row; keep the string format of the paper, e.g. the unicode minus sign). Choose the 3 rows yourself, at random among suitable ones:
- each of kind R, from three different tables or sections, recomputable from the main raw files (rows of groups N2_51_53_S1_S2, N7_tableS8_a, N8_tableS8_b, N5_S8);
- not a row that has a dup_of, and not a row that another row's dup_of points to;
- alteration 1: a point value moved by 2 units of its last printed digit (e.g. 7.9 -> 8.1 or 7.7);
- alteration 2: one end of an interval narrower than 20 points (or than .4 for unitless values such as c) moved by 3 points (% rows) or by .05 (unitless rows);
- alteration 3: your choice, of the kind a careless copy produces (two digits swapped, a sign lost, a wrong decimal), beyond the tolerance of LIST.md.
Write the key (row ids, field, original string, planted string) to ${A1}/control/PLANT_KEY.json. Compute the sha256 of both files (shasum -a 256). Do not write anything else, do not read any other file of the repository, do not git add.
In your answer give ONLY the two sha256 values, the number of rows in the planted list and a one-line note. Do NOT say which rows or values you changed.`

phase('Plant')
const planted = agent(plantPrompt, { label: 'planter', phase: 'Plant', schema: PLANT_SCHEMA, model: 'sonnet' })
phase('Recompute')
const recs = parallel(args.map((g) => () => agent(prompt(g), { label: `recompute ${g.task}`, phase: 'Recompute', schema: SCHEMA })))
const [p, r] = await Promise.all([planted, recs])
return { planted: p, recomputed: r.map((x, i) => ({ task: args[i].task, result: x })) }
