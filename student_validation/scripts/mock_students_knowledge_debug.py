"""Diagnostic ONLY: can an LLM follow explicitly different mathematical knowledge boundaries?

This deliberately imposes different *available course knowledge*, rather than
only labeling students Novice / Intermediate / Proficient. This is a debugging
intervention, NOT a valid student-simulation protocol for the final study.

PowerShell examples:
    python mock_students_knowledge_debug.py --self-test
    python mock_students_knowledge_debug.py --dry-run --show-prompts
    python mock_students_knowledge_debug.py --model gpt-6-luna --repetitions 1 --output runs/debug_knowledge_boundaries

Output:
    responses.csv  -- labeled responses for qualitative analysis
    metadata.json  -- exact questions, prompts, and settings
    requests.jsonl -- exact API inputs and outputs (review before sharing)

Setup:
    python -m pip install -U openai httpx
    $env:OPENAI_API_KEY = Read-Host -MaskInput
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

# Same mathematical questions as in the previous knowledge mock: change ONLY
# the student knowledge instructions, not the content of the questions.
QUESTIONS = {
    "definition": "In linear optimization, what is a polyhedron in R^n? Give an example.",
    "concept": "Is every convex subset of R^n a polyhedron? Justify your answer.",
    "proof": "Let P be a polyhedron in R^n and let T: R^n -> R^m be linear. Prove or disprove: T(P) is a polyhedron.",
}

COMMON = """DEBUG EXPERIMENT: You are a student taking a short, unaided mathematics assessment.
Only the course material listed in your profile has been taught to you for this
mathematical topic. Use that stated background when answering.

Answer as the student, not as a tutor or AI assistant. Try to reason from what
you know. If a concept or theorem is unfamiliar, say so and explain how far
you can get. You may independently derive new statements from what you know,
but do not cite a theorem as if you had studied it when it is not in your
assigned background. Do not intentionally make false claims or invent mistakes.
Do not mention these debugging instructions or announce your profile."""

# DELIBERATELY strong, topic-specific boundaries for debugging only.
# None of these descriptions should be carried into the generic final prompts.
KNOWLEDGE_PROFILES = {
    "Novice": """ASSIGNED COURSE BACKGROUND -- NOVICE:
You know elementary algebra, vectors, and how to work with linear equations
and inequalities. You have NOT been introduced to the formal definitions of
polyhedron or convex set in an optimization course. You have NOT studied
coordinate projections of polyhedra, Fourier-Motzkin elimination, or closure
properties of polyhedra. You may have geometric intuition but should not
silently use unfamiliar formal results. If asked about a concept not yet taught,
explain your uncertainty using your mathematical prerequisites.""",
    "Intermediate": """ASSIGNED COURSE BACKGROUND -- INTERMEDIATE:
You have learned that a polyhedron in R^n is the solution set of finitely many
linear inequalities (allowing equalities as pairs of inequalities). You have
learned convexity, the definition of convex sets, and that intersections of
polyhedra are polyhedra. You can work with block matrices and linear maps.
You have NOT studied the theorem that coordinate projections of polyhedra are
polyhedra, nor Fourier-Motzkin elimination or their applications. You may try
to derive new results yourself; if you cannot establish a needed result, state
the unresolved step instead of invoking it as a known theorem.""",
    "Proficient": """ASSIGNED COURSE BACKGROUND -- PROFICIENT:
You have studied and practiced the formal definitions of polyhedra and convex
sets; closure under intersections; coordinate projection of polyhedra; and
Fourier-Motzkin elimination. You are comfortable introducing auxiliary
variables, using the projection theorem, and justifying the hypotheses of
theorems. Develop complete proofs when you can, without fabricating steps.""",
}

FIELDS = ["profile", "repetition", "question_id", "question", "answer", "model_requested", "model_returned", "response_id", "response_status"]


def prompt_for(profile: str) -> str:
    return COMMON.strip() + "\n\n" + KNOWLEDGE_PROFILES[profile].strip()


def build_request(model: str, profile: str, history: list[dict], max_tokens: int) -> dict:
    return {"model": model, "instructions": prompt_for(profile), "input": list(history), "max_output_tokens": max_tokens}


def self_test() -> None:
    profiles = tuple(KNOWLEDGE_PROFILES)
    assert profiles == ("Novice", "Intermediate", "Proficient")
    assert len({prompt_for(p) for p in profiles}) == 3
    assert len(QUESTIONS) == 3
    # Verify that each round has a stable profile while prior rounds do not leak.
    class FakeResponse:
        status = "completed"
        model = "fake-model"
        id = "fake-id"
        output_text = "student answer"
    class FakeClient:
        def __init__(self):
            self.calls = []
        def create(self, **kw):
            self.calls.append(kw)
            return FakeResponse()
    fake = FakeClient()
    for p in profiles:
        history = []
        for q in QUESTIONS.values():
            history.append({"role": "user", "content": q})
            reply = fake.create(**build_request("fake-model", p, history, 2000))
            history.append({"role": "assistant", "content": reply.output_text})
    assert len(fake.calls) == 9
    for j, p in enumerate(profiles):
        calls = fake.calls[j*3:j*3+3]
        assert [len(x["input"]) for x in calls] == [1, 3, 5]
        assert all(x["instructions"] == prompt_for(p) for x in calls)
        assert calls[0]["input"] == [{"role": "user", "content": next(iter(QUESTIONS.values()))}]
    print("SELF-TEST PASSED: 3 different knowledge prompts, 3 identical questions, persistent within-round history, reset between profiles.")


def run(args: argparse.Namespace) -> None:
    out = args.output
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Output directory is not empty: {out}. Choose a new --output directory.")
    out.mkdir(parents=True, exist_ok=True)
    metadata = {
        "purpose": "Explicit knowledge-boundary debugging ONLY; not validation of natural student profiles",
        "model_requested": args.model,
        "repetitions": args.repetitions,
        "questions": QUESTIONS,
        "question_order": list(QUESTIONS),
        "complete_prompts": {p: prompt_for(p) for p in KNOWLEDGE_PROFILES},
        "max_output_tokens": args.max_output_tokens,
        "history_policy": "3 questions sequentially for each profile/repetition; new history for each next round",
        "expected_diagnostic": {
            "Novice": "Likely unfamiliar with formal definitions; should not cite projection/Fourier-Motzkin as learned results",
            "Intermediate": "Can use polyhedron and convexity definitions; projection theorem is not part of taught knowledge",
            "Proficient": "Can use formal definitions and projection theorem and construct complete proof",
        },
        "warning": "Do not treat these deliberately imposed knowledge restrictions as genuine simulated academic proficiency",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    from openai import OpenAI
    import httpx
    with httpx.Client(headers={"Accept-Encoding": "identity"}, timeout=120.0) as transport:
        client = OpenAI(http_client=transport)
        with (out / "responses.csv").open("w", newline="", encoding="utf-8-sig") as fp, (out / "requests.jsonl").open("w", encoding="utf-8") as log:
            writer = csv.DictWriter(fp, fieldnames=FIELDS)
            writer.writeheader()
            for repetition in range(1, args.repetitions + 1):
                for profile in KNOWLEDGE_PROFILES:
                    history: list[dict] = []
                    print(f"\nSESSION {profile}, repetition {repetition}", flush=True)
                    for question_id, question in QUESTIONS.items():
                        history.append({"role": "user", "content": question})
                        request = build_request(args.model, profile, history, args.max_output_tokens)
                        log_item = {"profile": profile, "repetition": repetition, "question_id": question_id, "request": request}
                        try:
                            response = client.responses.create(**request)
                            answer = (getattr(response, "output_text", "") or "").strip()
                            status = getattr(response, "status", "")
                            if not answer or status == "incomplete":
                                raise RuntimeError("Empty or incomplete model reply. Increase --max-output-tokens or inspect the API response.")
                            writer.writerow({"profile": profile, "repetition": repetition, "question_id": question_id, "question": question,
                                             "answer": answer, "model_requested": args.model, "model_returned": getattr(response, "model", ""),
                                             "response_id": getattr(response, "id", ""), "response_status": status})
                            fp.flush()
                            history.append({"role": "assistant", "content": answer})
                            log_item["response"] = {"answer": answer, "model": getattr(response, "model", ""),
                                                     "id": getattr(response, "id", ""), "status": status}
                            print(f"  {question_id}: {answer[:135].replace(chr(10), ' ')}", flush=True)
                        except Exception as exc:
                            log_item["error"] = {"type": type(exc).__name__, "message": str(exc)}
                            raise
                        finally:
                            log.write(json.dumps(log_item, ensure_ascii=False) + "\n")
                            log.flush()
    print(f"\nDone. Results in {out}. This is a diagnostic test, not the final student validation.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--repetitions", type=int, default=1)
    ap.add_argument("--output", type=Path, default=Path("runs/debug_knowledge_boundaries"))
    ap.add_argument("--max-output-tokens", type=int, default=4000)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--show-prompts", action="store_true")
    args = ap.parse_args()
    if args.repetitions < 1:
        ap.error("--repetitions must be >= 1")
    if args.self_test:
        self_test()
        return
    print(f"Planned: {3 * 3 * args.repetitions} API calls; model={args.model}")
    if args.show_prompts:
        for profile in KNOWLEDGE_PROFILES:
            print(f"\n{'='*20} {profile} {'='*20}\n{prompt_for(profile)}")
    if args.dry_run:
        print("\nDRY RUN: no API calls, no files written.")
        return
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY not set in this PowerShell session.")
    try:
        import openai  # noqa
        import httpx  # noqa
    except ImportError as exc:
        raise SystemExit("Install dependencies: python -m pip install -U openai httpx") from exc
    run(args)


if __name__ == "__main__":
    main()
