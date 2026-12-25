# Where the programs behind Tables 1, 3 and 5 are, and how to run them from Git alone (2026-12-24)

The pages of this folder name temporary folders on the owner's Mac. The programs in them were committed when the pages were written; only the public raw files of DIMED were temporary. Their per-photo errors are stored in `results/dimed_errors/errors_44runs.npz`.

| Printed | Page | Program in Git | Made again on 2026-12-24 from committed files |
|---|---|---|---|
| Table 5, columns 1, 2 and 4; abstract 7.9 [5.4, 10.7] and -15.3 [-19.7, -11.7] | `CLAIM2_RULING.md` | `evidence/recount_x7/recount.py` (sha256 d8a90978...) | `python code/claim2_recount.py`: seeds 0 and 1, 242 lines each, none different |
| Table 3, line tables | `LINES_RESULT.md` | `lines/A/extract.py`, `run_lines.py`, `tables.py` | `lines/A/tables.md`: 164 lines, none different |
| Numbers of `code/paper_numbers.out.txt` | `reports/NUMBERS.md` | `code/paper_numbers.py` | 51 lines, none different |

**How.** The first row needs nothing else. For the others, write the public files back first:

    python code/dimed_store.py unpack results/dimed_errors/errors_44runs.npz <new folder>
    python code/paper_numbers.py <new folder> > <file>
    # in a copy of lines/A:
    python extract.py <new folder> e.npz
    python run_lines.py main part_main.json; python run_lines.py variants part_variants.json; python run_lines.py models part_models.json
    python tables.py

**What this does not show.** That the stored errors equal the public files: they were packed from them on 2026-12-23, and the raw files are no longer on this Mac. The audit A2 also ran `recount.py` with the same output, but on files rebuilt from the same stored errors, so that is no second source.

**Other temporary folders** that older pages name (checks and reviews, about 6,600 small files) are saved outside Git in `local_archive/cited_scratch_2026-12-24.tar.gz` on this Mac, because some hold text of others. Nothing printed in the paper depends on them as far as the number list shows.
