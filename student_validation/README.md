# Student simulator validation history

These folders preserve the original machine outputs, not a re-generation or a re-grading.

| Folder | Purpose | Records |
|---|---|---:|
| `early_original` | Early generic profile test, original questions | 9 |
| `format_contrast` | Radical formatting/linguistic role contrast | 9 |
| `canary` | Canary prompt-delivery test | 3 |
| `knowledge_debug` | Subject-specific knowledge restrictions debugging | 9 |
| `v3_strict` | V3 knowledge-boundary prompts, original questions | 27 |
| `v4_original_questions` | V4 prompts, original questions | 27 |
| `improved_emh` | Improved restrictive V4, easy/medium/hard validation | 27 |
| `original_emh` | Original simple V2, same easy/medium/hard validation | 27 |

Each complete run includes the original `responses.csv`, `metadata.json`, and `requests.jsonl` where those were uploaded. Blank `blind_review.csv` is also included when available; **blank scores are not actual judge results**.

The report's exploratory manual summary of the final matched question-set comparison was:

| Student | Original average (/2) | Improved average (/2) |
|---|---:|---:|
| Novice | 2.00 | 1.22 |
| Intermediate | 2.00 | 1.67 |
| Proficient | 2.00 | 2.00 |

These were reported manual assessments in prior analysis, not independently regenerated scores. Use `archive/original_emh/responses.csv` and `archive/improved_emh/responses.csv` for blinded independent re-grading before statistical claims.

The initial experiments asked the questions in sequence within each student/repetition, **without feedback**, and reset history between rounds. The matched tutor experiments use a different set of exercises (Tovey 4.7.8, 4.7.65, 4.7.74).
