# Adaptive Socratic Tutor — reproducible experiments (v2)

Research code and artifacts for the ISYE 6661 project, based on Craig Tovey,
*Linear Optimization and Duality*, Section 4.7 (2021).

There are two separate experiments:

1. **Student simulator validation**: prior Original vs Improved profile prompting
   tests, with original scripts, responses, metadata, and review forms in
   `student_validation/`.
2. **Tutor evaluation**: three tutors (`standard`, `baseline`, `improved`) ×
   three students (`Novice`, `Intermediate`, `Proficient`) × three Tovey exercises
   (`4.7.8` E, `4.7.65` M, `4.7.74` D) × three repetitions = **81 dialogues**.

The **completed initial tutor experiment (v1)** is archived unmodified in
`tutor_evaluation/archive/full_81_v1/` (81 conversations, 27 shared initial
student messages, 81 judge evaluations, summaries). Version 2 corrects a
confirmed stopping bug and adds explicit assessment of transfer stages.
**The completed v2 run has now been added as a frozen, separately archived dataset.**

## Folder structure

```text
student_validation/
  archive/                     # earlier student validation responses/requests/metadata
  scripts/                     # original simulator scripts

tutor_evaluation/
  experiment.py                # CLI: plan, run, judge, report
  export_overleaf.py           # optional Section 4.5 LaTeX export, without editing report
  exercises.json               # Tovey 4.7.8, 4.7.65, 4.7.74
  rubric.json                  # the unchanged six-criterion, 0-2/N/A rubric
  prompts/students/            # identical assessment + tutoring student texts to v1
  prompts/tutors/              # identical baseline/improved texts to v1
  archive/full_81_v1/          # preserved v1 run results
  archive/full_81_v2/          # completed v2 run, scores and transfer metrics
  tests/test_experiment.py     # 9 offline regression/unit tests
  runs/                        # future v2 outputs (Git-ignored)
```

The book PDF is not redistributed; exercises are referenced by number and
briefly stated in `exercises.json`.

## What changed in v2, and what did not

**Unchanged:** all tutor/student prompt text files (matching `config.json`
hashes from v1), mathematical exercises, original rubric, 3×3×3×3 design,
student profile knowledge limits, matched initial attempts, and the default
maximum of 8 tutor turns. The standard LLM still has no tutor-specific prompt.
No screening or replacement of Tovey problems was performed.

**Changed:**

- `expects_response()` now recognizes instructions to solve a related exercise,
  even without a question mark. In the archived run, **18** Improved Tutor
  transcripts ended prematurely after such an invitation; the new code catches
  all 18. Tutor statements with no further task still end the dialogue.
- The blinded judge still scores the **same six rubric criteria**, but records
  explicit `transfer_observation` fields in addition: `original_completed`,
  `opportunity`, `initiated`, `attempted`, `independent_solution` and 1-indexed
  transcript turn references. The first substantive answer to the related task
  must be complete and correct without further tutor help to qualify as an
  *independent solution*; an invitation alone is never credited as success.
- `transfer_metrics.csv` reports observations per transcript;
  `transfer_summary.csv` reports their counts and conditional rates, with
  appropriate denominators. Rubric `summary.csv` still excludes N/A scores.
- v2 uses a fresh output directory and a `protocol_version` in `config.json`.
  The evaluator refuses to mix v1 transcripts with the new protocol.

## Windows PowerShell — running the v2 experiment

Unzip the repository into a **new folder** (do not overwrite the first run),
open PowerShell in that folder, and check your API key:

```powershell
$env:OPENAI_API_KEY = Read-Host -Prompt 'OpenAI API key' -MaskInput
python -m unittest discover -s tutor_evaluation/tests -v
python tutor_evaluation/experiment.py plan --repetitions 3 --max-tutor-turns 8
```

The tests use a fake API (no OpenAI calls, no costs). The actual experiment
uses OpenAI's Responses API via the Python standard library.

### (Optional) Small pilot: three dialogues

```powershell
python tutor_evaluation/experiment.py run --exercises 4.7.65 --profiles Novice --repetitions 1 --max-tutor-turns 8 --initial-states-from tutor_evaluation/archive/full_81_v1/initial_states.jsonl --output tutor_evaluation/runs/v2_pilot
python tutor_evaluation/experiment.py judge --run-dir tutor_evaluation/runs/v2_pilot
python tutor_evaluation/experiment.py report --run-dir tutor_evaluation/runs/v2_pilot
```

### Full v2: 81 dialogues and their blind evaluations

```powershell
python tutor_evaluation/experiment.py run --repetitions 3 --max-tutor-turns 8 --allow-full-run --initial-states-from tutor_evaluation/archive/full_81_v1/initial_states.jsonl --output tutor_evaluation/runs/full_81_v2
python tutor_evaluation/experiment.py judge --run-dir tutor_evaluation/runs/full_81_v2
python tutor_evaluation/experiment.py report --run-dir tutor_evaluation/runs/full_81_v2
```

The first command imports and reuses **the exact 27 starting student messages
from v1** (no need to regenerate them); it creates 81 new tutoring dialogues.
The judge scores the new transcripts. Do **not** copy v1 conversations or
judgments into the `full_81_v2` folder. New API calls still incur charges;
at 8 tutor turns there can be up to 1,296 tutor/student message-generation
calls plus 81 judge calls, excluding retries. A small pilot is recommended.

**Resume:** If interrupted, rerun the exact same `run` command with the same
arguments and output directory. The runner will skip completed dialogue IDs.
The `judge` command also skips completed judgments. For a smaller batch, pass
`--max-jobs 3` to the `run` or `judge` command. Do not change material prompts,
model names, or run flags while resuming an existing v2 output directory.

## Where to find and inspect results

All v2 output files appear in `tutor_evaluation/runs/full_81_v2/`:

| File | Meaning |
| --- | --- |
| `config.json` | Protocol version, models, settings, material/source hashes |
| `initial_states.jsonl` | 27 v1 initial student messages reused, matched across tutors |
| `conversations.jsonl` | 81 newly generated transcripts with `stop_reason` |
| `evaluations.jsonl` | Blind judge's full six scores and transfer observations |
| `scores.csv` | Six criterion scores with rationales and evidence turns |
| `summary.csv`, `summary.md` | Rubric means and valid N/A counts |
| `transfer_metrics.csv` | Whether a transfer task was proposed, attempted, independently solved |
| `transfer_summary.csv` | Stage counts and conditional rates by tutor/profile/difficulty |
| `errors.jsonl` | API/validation failures if any |

Inspect all-tutor transfer counts in PowerShell:

```powershell
Import-Csv .\tutor_evaluation\runs\full_81_v2\transfer_summary.csv |
  Where-Object { $_.group_by -eq 'all' } |
  Format-Table tutor,n_opportunities,n_initiated,n_attempted,n_independent_solutions -AutoSize
```

Rates are `initiated / opportunities`, `attempted / initiated`, and
`independent_solutions / attempted`. A zero denominator is left blank, not
interpreted as zero. **Do not treat the results as measurements of human learning.**
Human review of a blinded sample is recommended for mathematical validity and
ambiguous transfer classifications.

## Optional LaTeX export — only Section 4.5

After all 81 v2 dialogues and 81 v2 judgments are complete:

```powershell
python tutor_evaluation/export_overleaf.py --run-dir tutor_evaluation/runs/full_81_v2 --output tutor_evaluation/runs/full_81_v2/overall_comparison.tex
```

This writes only the **body** of `\subsection{Overall Comparison}`; it does not
modify Section 3, the rest of Section 4, or any part of the Overleaf document.
The new transfer results can be analyzed alongside the unchanged rubric scores
before producing a final paper. The archived `overall_comparison.tex` is v1
and must not be mistaken for the new results.

## Git / reproducibility

This ZIP contains a local Git repository with commits. Its `.gitignore` excludes
future runs, secret environment variables, caches, and API keys by default.
The historical v1 outputs are included deliberately under `archive/`; review
any transcripts before publishing a public repository.

To publish privately through GitHub CLI after authentication:

```powershell
gh auth login
gh repo create adaptive-socratic-tutor-experiments --private --source . --remote origin --push
```

No GitHub remote has been created by this ZIP. Both completed v1 and v2
runs are stored in `tutor_evaluation/archive/`; future working outputs under
`runs/` are intentionally ignored by Git. v1/v2 are **separate** runs
and should not be pooled as if independent samples, particularly since they
reuse the same initial messages.

## Completed v2 results and report

A frozen copy of the completed 81-dialogue v2 experiment is included at
`tutor_evaluation/archive/full_81_v2/` (config, transcripts, 81 evaluations, 27 shared
initial attempts, scores, summaries and transfer data). The full Section 4.5
Overall Comparison with four tables is in `docs/overall_comparison_section4_v2.tex`.

For all completed experiments, avoid conflating LLM-evaluator scores with
measured human learning outcomes. Inspect transcripts for mathematical validity
and note that two novice transfer cases ended without an attempted answer.

## Publish to GitHub (private recommended)

Create a **new empty private** repository on GitHub named
`adaptive-socratic-tutor-experiments`; do **not** pre-create a README, .gitignore,
or license. Then, from the root folder on Windows PowerShell:

```powershell
git status
git remote add origin https://github.com/rcorreaa/adaptive-socratic-tutor-experiments.git
git push -u origin main
```

If the `origin` remote already exists, use `git remote -v` to check it instead of
adding it twice. If prompted, use a GitHub browser login or credential manager;
do not embed an API token or password in the remote URL.
