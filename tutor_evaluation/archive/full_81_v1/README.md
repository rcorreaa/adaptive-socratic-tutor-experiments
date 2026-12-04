# Archived first full run (v1)

These eight files are the **unaltered user-uploaded outputs** of the first
81-conversation run (3 tutors × 3 simulated student profiles × 3 Tovey exercises
× 3 repetitions). They are the source of the observed original results.

- `config.json`: original config and hashes of mathematical prompts/materials.
- `initial_states.jsonl`: the 27 shared first attempts. **This file is used as
  read-only input for v2**, to hold the initial messages fixed across revisions.
- `conversations.jsonl`, `evaluations.jsonl`: the original full transcripts and judgments.
- `scores.csv`, `summary.csv`, `summary.md`, `overall_comparison.tex`: prior reports.

The 2026-12-03 runner prematurely stopped some conversations when a tutor
assigned a *related exercise* in a declarative sentence. Do not combine v1 and
v2 judgments into one dataset or treat them as independent replicates; v2
changes the dialogue termination protocol and transfer-stage evaluation.

The historical v1 results are left untouched and the v2 runner refuses to
judge v1 transcripts using the new schema.
