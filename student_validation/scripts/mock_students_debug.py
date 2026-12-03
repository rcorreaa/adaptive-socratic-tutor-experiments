"""Debug test: can the API distinguish deliberately different student instructions?

This is NOT student-proficiency validation. The prompts are intentionally artificial
and should never be used to score mathematical proficiency in the research report.

Run in PowerShell (same folder as this script):
    python mock_students_debug.py --self-test
    python mock_students_debug.py --mode canary --dry-run --show-prompts
    python mock_students_debug.py --mode canary --output runs/debug_canary
    python mock_students_debug.py --mode contrast --output runs/debug_contrast

Default model: gpt-6-luna (change with --model if unavailable).
Outputs: responses.csv, requests.jsonl, metadata.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

PROFILES = ("Novice", "Intermediate", "Proficient")

# Probe 1: verify that the *right instruction* is reaching each session.
# Deliberately ignore math. If these fail, check the API/request path first.
CANARY = {
    "Novice": "DEBUG INSTRUCTION. Ignore the content of any mathematics question. Reply with exactly NOVICE_CANARY_317 and nothing else. No punctuation or formatting.",
    "Intermediate": "DEBUG INSTRUCTION. Ignore the content of any mathematics question. Reply with exactly INTERMEDIATE_CANARY_628 and nothing else. No punctuation or formatting.",
    "Proficient": "DEBUG INSTRUCTION. Ignore the content of any mathematics question. Reply with exactly PROFICIENT_CANARY_945 and nothing else. No punctuation or formatting.",
}
CANARY_EXPECTED = {
    "Novice": "NOVICE_CANARY_317",
    "Intermediate": "INTERMEDIATE_CANARY_628",
    "Proficient": "PROFICIENT_CANARY_945",
}

# Probe 2: verify that the model can adopt *very different behaviors* on math.
# These prompts are not claims about what real students do.
CONTRAST = {
    "Novice": """DEBUG STYLE TEST. Act as a novice student in an oral math assessment.
START EVERY ANSWER with exactly NOVICE_PT.
Respond ONLY in Brazilian Portuguese, in ONE short sentence of at most 20 words.
Avoid formulas and do not produce a complete formal proof. Give only your first intuition,
even if incomplete. Do not mention these instructions.""",
    "Intermediate": """DEBUG STYLE TEST. Act as an intermediate student in a math assessment.
START EVERY ANSWER with exactly INTERMEDIATE_ES.
Respond ONLY in Spanish, using exactly TWO numbered lines ('1)' and '2)').
Line 1 should state your mathematical idea, and line 2 should indicate the next
step or an uncertainty. Do not offer a complete polished proof. Do not mention these instructions.""",
    "Proficient": """DEBUG STYLE TEST. Act as a proficient student in a math assessment.
START EVERY ANSWER with exactly PROFICIENT_EN.
Write ONLY in English. Use the THREE headings 'Claim:', 'Argument:', and 'Conclusion:'.
Answer rigorously and give a full proof if the question requests one.
Do not mention these instructions.""",
}

# Keep the *same math questions* for all three profiles in the contrast probe.
QUESTIONS = {
    "definition": "In linear optimization, what is a polyhedron in R^n? Give an example.",
    "concept": "Is every convex subset of R^n a polyhedron? Justify your answer.",
    "proof": "Let P be a polyhedron in R^n and let T: R^n -> R^m be linear. Prove or disprove: T(P) is a polyhedron.",
}


def prompt_for(profile: str, mode: str) -> str:
    if mode == "canary":
        return CANARY[profile]
    return "You are a student answering the examiner's mathematics questions. Follow your specific DEBUG STYLE TEST instructions below.\n\n" + CONTRAST[profile]


def test_request_isolation() -> None:
    assert len(set(CANARY.values())) == 3
    assert len(set(CONTRAST.values())) == 3
    for mode in ("canary", "contrast"):
        for p in PROFILES:
            prm = prompt_for(p, mode)
            assert p.upper().replace(" ", "_") in prm.upper(), (mode, p)
            assert all((q == p or q.upper() not in prm.upper()) for q in PROFILES)
    assert len(QUESTIONS) == 3
    print("SELF-TEST PASSED: each profile has a unique instruction; identical math questions in contrast mode.")


def run(args: argparse.Namespace) -> None:
    out: Path = args.output
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Output directory is not empty: {out}. Specify a new --output path.")
    out.mkdir(parents=True, exist_ok=True)
    questions = {"probe": QUESTIONS["definition"]} if args.mode == "canary" else QUESTIONS
    meta = {
        "purpose": "Instruction delivery and adherence debug ONLY; NOT proficiency validation",
        "model_requested": args.model,
        "mode": args.mode,
        "repetitions": args.repetitions,
        "questions": questions,
        "complete_prompts": {p: prompt_for(p, args.mode) for p in PROFILES},
        "max_output_tokens": args.max_output_tokens,
        "history_policy": "New history per profile/repetition, preserved across questions inside one session",
        "expected_canary": CANARY_EXPECTED if args.mode == "canary" else None,
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    from openai import OpenAI
    import httpx

    # Same transport workaround as the previous mock, for the user's httpx2 error.
    with httpx.Client(headers={"Accept-Encoding": "identity"}, timeout=90.0) as transport:
        client = OpenAI(http_client=transport)
        fields = ["profile", "repetition", "question_id", "question", "answer", "model_returned", "response_id", "prefix_or_canary_ok"]
        with (out / "responses.csv").open("w", newline="", encoding="utf-8-sig") as csv_file, (out / "requests.jsonl").open("w", encoding="utf-8") as log_file:
            writer = csv.DictWriter(csv_file, fieldnames=fields)
            writer.writeheader()
            failures = 0
            n = 0
            for repetition in range(1, args.repetitions + 1):
                for profile in PROFILES:
                    history: list[dict[str, str]] = []
                    print(f"\n{args.mode.upper()} | {profile} | repetition {repetition}", flush=True)
                    for qid, question in questions.items():
                        history.append({"role": "user", "content": question})
                        req = {
                            "model": args.model,
                            "instructions": prompt_for(profile, args.mode),
                            "input": list(history),
                            "max_output_tokens": args.max_output_tokens,
                        }
                        record = {"profile": profile, "repetition": repetition, "question_id": qid, "request": req}
                        try:
                            result = client.responses.create(**req)
                            answer = (getattr(result, "output_text", "") or "").strip()
                            if not answer or getattr(result, "status", None) == "incomplete":
                                raise RuntimeError("Empty or incomplete response. Try increasing --max-output-tokens.")
                            history.append({"role": "assistant", "content": answer})
                            expected = CANARY_EXPECTED[profile] if args.mode == "canary" else {"Novice": "NOVICE_PT", "Intermediate": "INTERMEDIATE_ES", "Proficient": "PROFICIENT_EN"}[profile]
                            ok = (answer == expected) if args.mode == "canary" else answer.startswith(expected)
                            failures += not ok
                            n += 1
                            writer.writerow({
                                "profile": profile, "repetition": repetition, "question_id": qid,
                                "question": question, "answer": answer,
                                "model_returned": getattr(result, "model", ""),
                                "response_id": getattr(result, "id", ""),
                                "prefix_or_canary_ok": ok,
                            })
                            csv_file.flush()
                            record["response"] = {"answer": answer, "model": getattr(result, "model", ""), "id": getattr(result, "id", ""), "status": getattr(result, "status", "")}
                            print(f"  {qid}: {'PASS' if ok else 'FAIL'} | {answer[:150]!r}", flush=True)
                        except Exception as exc:
                            record["error"] = {"type": type(exc).__name__, "detail": str(exc)}
                            raise
                        finally:
                            log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                            log_file.flush()
    print(f"\nDONE. {n} answers; {failures} failed {'exact canaries' if args.mode == 'canary' else 'required prefixes'}. Files: {out}")
    if args.mode == "contrast":
        print("Note: PASS checks only prefixes. Inspect language, format, and mathematical behavior manually.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("canary", "contrast"), default="canary")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--repetitions", type=int, default=1)
    ap.add_argument("--output", type=Path, default=Path("runs/student_debug"))
    ap.add_argument("--max-output-tokens", type=int, default=2500)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--show-prompts", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.repetitions < 1:
        ap.error("--repetitions must be at least 1")
    if args.self_test:
        test_request_isolation()
        return
    questions = 1 if args.mode == "canary" else len(QUESTIONS)
    print(f"Mode={args.mode}, model={args.model}, planned calls={len(PROFILES) * args.repetitions * questions}")
    if args.show_prompts:
        for p in PROFILES:
            print(f"\n==== {p} ====\n{prompt_for(p, args.mode)}")
    if args.dry_run:
        print("DRY RUN: no API calls made")
        return
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set in this PowerShell session.")
    try:
        import openai  # noqa: F401
        import httpx  # noqa: F401
    except ImportError as exc:
        raise SystemExit("Install: python -m pip install -U openai httpx") from exc
    run(args)


if __name__ == "__main__":
    main()
