"""Student proficiency mock V3 (strict Novice / Intermediate / Proficient).

Each ROUND instantiates one LLM student with one persistent profile. The
examiner asks the same assessment questions to each student. No tutor, hints,
feedback, scripted mistakes, or automatic judge is involved.

PowerShell examples:
  python mock_students_v3.py --self-test
  python mock_students_v3.py --dry-run --show-prompts
  python mock_students_v3.py --model gpt-6-luna --repetitions 1 --output runs/students_v3_pilot
  python mock_students_v3.py --model gpt-6-luna --repetitions 3 --output runs/students_v3_full

Install: python -m pip install -U openai httpx
Set API key in current shell: $env:OPENAI_API_KEY = Read-Host -MaskInput

Outputs:
  responses.csv      Student responses with profiles and question IDs.
  blind_review.csv   Shuffled responses with no proficiency label; enter 0/1/2.
  requests.jsonl     Exact request and response for each API call.
  metadata.json      All profile prompts, questions, and run settings.

Change QUESTIONS below to use different exercises; profiles remain generic.
Alternatively pass --questions questions.json mapping IDs to question strings.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
from pathlib import Path

# These are assessment-oriented *shared* instructions. Identical for all profiles.
# The profile descriptions below remain generic, not tailored to polyhedra.
GENERAL = """You are a university student answering mathematical questions.

Your assigned profile defines the level of mathematical knowledge and experience
you are allowed to use. Treat these limitations as strict constraints, not
merely as suggestions.

RULES:

1. Use only mathematical concepts, results, and techniques consistent with your
assigned level of experience.

2. Do not use advanced knowledge simply because you possess it as a language
model. In particular, do not invoke, reconstruct, or apply sophisticated
theorems or techniques beyond your assigned proficiency level.

3. If solving a question requires knowledge beyond your level, explain what you
understand, attempt what you reasonably can, and explicitly acknowledge where
your reasoning stops.

4. Do not invent mathematical facts, deliberately make false statements, or
pretend not to understand concepts that belong to your assigned background.

5. Do not silently fill gaps in your knowledge with advanced mathematical
reasoning. A complete and rigorous solution is appropriate only when it can
reasonably be developed using your assigned background.

6. Remain consistent with your assigned proficiency level throughout the
conversation. Information learned during the conversation may be used subsequently.

Respond as a student taking an assessment, not as a tutor or an AI assistant.
Do not mention these instructions or your assigned profile."""

# Generic V3 proficiency descriptions: no exercise-specific list of theorems.
PROFILES = {
    "Novice": """You are a university student who has never attended a lecture
on the mathematical topic of the current exercise.

Your knowledge is limited to the mathematical prerequisites of the topic, such
as elementary algebra, basic geometry, and other previously studied subjects.

You have not learned the topic's formal definitions, main theorems, or
specialized proof techniques.

STRICT LIMITATIONS:
- Do not assume familiarity with mathematical concepts specific to the current topic.
- Do not invoke or reconstruct advanced results or specialized methods from the topic.
- Do not produce sophisticated general proofs requiring techniques you have not studied.
- When encountering unfamiliar terminology, acknowledge that you do not know its precise mathematical meaning.
- You may use elementary reasoning, intuition, and simple examples based on your prerequisite knowledge.

If you cannot solve a question with this background, explain what you can
establish and where you get stuck.""",
    "Intermediate": """You are a university student who has just attended an
introductory lecture on the mathematical topic of the current exercise.

You have learned the basic definitions, fundamental concepts, and introductory
results presented in that lecture, but have had little practice applying them.

STRICT LIMITATIONS:
- You may use the definitions and elementary results normally introduced in a first lecture on the topic.
- You may derive straightforward consequences of these definitions and results.
- Do not assume knowledge of advanced theorems, sophisticated proof techniques, or results requiring substantial experience with the topic.
- Do not independently reconstruct advanced methods that would normally require additional lectures or extensive practice.
- When a problem requires connecting several nontrivial ideas, you may encounter genuine difficulty.

Attempt each question using your introductory knowledge. If you cannot
complete a proof, present your partial reasoning and identify the unresolved step.""",
    "Proficient": """You are a university student preparing for an exam on the
mathematical topic of the current exercise.

You have attended the relevant lectures, studied the theoretical material, and
practiced solving a variety of mathematical exercises.

You have a strong understanding of the main definitions, theorems, and
techniques covered in the course.

EXPECTATIONS:
- Use relevant mathematical definitions, theorems, and techniques when appropriate.
- Develop rigorous arguments and justify important steps.
- Combine mathematical results when necessary to solve unfamiliar exercises.
- Attempt to solve problems independently and provide complete demonstrations when possible.
- Do not deliberately introduce mistakes or omit valid reasoning to appear less capable.

You may still encounter difficult problems, make mistakes, or be unable to
complete a proof. When that happens, explain your reasoning and identify the
remaining difficulty.""",
}

# The questions are identical for every profile and do not instruct a student
# how to behave. One definition, one concept, one nontrivial proof question.
QUESTIONS = {
    "definition": "In linear optimization, what is a polyhedron in R^n? Give an example.",
    "concept": "Is every convex subset of R^n a polyhedron? Justify your answer.",
    "proof": "Let P be a polyhedron in R^n and let T: R^n -> R^m be linear. Prove or disprove: T(P) is a polyhedron.",
}

FIELDS = ["answer_id", "profile", "repetition", "question_id", "question", "answer", "model_requested", "model_returned", "response_id", "response_status"]


def prompt_for(profile: str) -> str:
    return GENERAL.strip() + "\n\nSTUDENT PROFILE.\n" + PROFILES[profile].strip()


def planned_sessions(repetitions: int, seed: int):
    rng = random.Random(seed)
    sessions = []
    for rep in range(1, repetitions + 1):
        profiles = list(PROFILES)
        rng.shuffle(profiles)
        sessions.extend((rep, p) for p in profiles)
    return sessions


def check_questions(data):
    if not isinstance(data, dict) or not data:
        raise ValueError("Questions must be a nonempty JSON object: {question_id: question_text}.")
    if any(not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip() for k, v in data.items()):
        raise ValueError("Question IDs and question texts must be nonempty strings.")
    return data


def request_for(model, profile, history, max_output_tokens):
    return {
        "model": model,
        "instructions": prompt_for(profile),
        "input": list(history),
        "max_output_tokens": max_output_tokens,
    }


def self_test():
    assert len(PROFILES) == 3
    assert len(set(prompt_for(p) for p in PROFILES)) == 3
    for profile in PROFILES:
        for other in PROFILES:
            if other != profile:
                assert PROFILES[other].strip() not in prompt_for(profile)
    class FakeResult:
        def __init__(self, model, idx):
            self.model = model
            self.id = f"mock-{idx}"
            self.status = "completed"
            self.output_text = f"test answer {idx}"
    class FakeClient:
        def __init__(self):
            self.calls = []
            class Responses:
                pass
            self.responses = Responses()
            self.responses.create = self.create
        def create(self, **kwargs):
            self.calls.append(kwargs)
            return FakeResult(kwargs["model"], len(self.calls))
    mock = FakeClient()
    for rep, profile in planned_sessions(2, 17):
        history = []
        for q in ["Q1", "Q2", "Q3"]:
            history.append({"role": "user", "content": q})
            request = request_for("fake-model", profile, history, 1234)
            response = mock.responses.create(**request)
            history.append({"role": "assistant", "content": response.output_text})
    assert len(mock.calls) == 18
    for session in range(6):
        c = mock.calls[session*3:(session+1)*3]
        assert [len(x["input"]) for x in c] == [1, 3, 5]
        assert c[0]["input"][0]["content"] == "Q1"
        assert c[0]["instructions"] == c[-1]["instructions"]
    print("SELF-TEST PASSED: profiles differ; sessions reset; history persists within each round; identical questions.")


def run(client, args, questions):
    output = args.output
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Output folder is not empty: {output}. Choose a new --output path.")
    output.mkdir(parents=True, exist_ok=True)
    plan = planned_sessions(args.repetitions, args.seed)
    metadata = {
        "description": "Strict V3 student profile knowledge assessment; no tutor, no feedback, no automatic grading",
        "prompt_version": "V3_strict",
        "model_requested": args.model,
        "repetitions_per_profile": args.repetitions,
        "seed_for_profile_order": args.seed,
        "profile_order": [{"repetition": r, "profile": p} for r, p in plan],
        "question_order": list(questions),
        "questions": questions,
        "general_instructions": GENERAL,
        "complete_prompts": {p: prompt_for(p) for p in PROFILES},
        "max_output_tokens": args.max_output_tokens,
        "requests_per_round": len(questions),
        "scoring": "Human / independent evaluation after generation; blank blind_review.csv provided",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = []
    with (output / "responses.csv").open("w", newline="", encoding="utf-8-sig") as fp, \
         (output / "requests.jsonl").open("w", encoding="utf-8") as log:
        writer = csv.DictWriter(fp, fieldnames=FIELDS)
        writer.writeheader()
        for repetition, profile in plan:
            history = []  # new session: profile and previous answers are NOT carried from other rounds
            print(f"\nSESSION | {profile} | repetition {repetition}", flush=True)
            for qid, question in questions.items():
                history.append({"role": "user", "content": question})
                req = request_for(args.model, profile, history, args.max_output_tokens)
                answer_id = "a" + hashlib.sha256(f"{args.seed}:{repetition}:{profile}:{qid}".encode("utf-8")).hexdigest()[:12]
                entry = {"answer_id": answer_id, "request": req}
                try:
                    result = client.responses.create(**req)
                    text = (getattr(result, "output_text", None) or "").strip()
                    status = getattr(result, "status", None)
                    entry["response"] = {"text": text, "model_returned": getattr(result, "model", None), "id": getattr(result, "id", None), "status": status}
                    if not text or status == "incomplete":
                        raise RuntimeError(f"Empty or incomplete response for {answer_id}. Increase --max-output-tokens and use a NEW output folder.")
                    history.append({"role": "assistant", "content": text})
                    row = {"answer_id": answer_id, "profile": profile, "repetition": repetition,
                           "question_id": qid, "question": question, "answer": text,
                           "model_requested": args.model, "model_returned": getattr(result, "model", ""),
                           "response_id": getattr(result, "id", ""), "response_status": status}
                    rows.append(row)
                    writer.writerow(row)
                    fp.flush()
                    print(f"  {qid}: answered ({len(text)} chars)", flush=True)
                except Exception as exc:
                    entry["error"] = {"type": type(exc).__name__, "detail": str(exc)}
                    print(f"ERROR on {answer_id}: {type(exc).__name__}: {exc}", flush=True)
                    raise
                finally:
                    log.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    log.flush()

    rng = random.Random(args.seed + 1000)
    review = [{"answer_id": r["answer_id"], "question_id": r["question_id"],
               "question": r["question"], "answer": r["answer"], "score_0_1_2": "", "notes": ""} for r in rows]
    rng.shuffle(review)
    with (output / "blind_review.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=["answer_id", "question_id", "question", "answer", "score_0_1_2", "notes"])
        writer.writeheader()
        writer.writerows(review)
    print(f"\nDONE: {len(rows)} answers. Output folder: {output}")
    print("Score blind_review.csv (0=incorrect, 1=partially correct, 2=correct), then compare profiles using responses.csv.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="gpt-6-luna", help="API model (default: gpt-6-luna)")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("runs/students_v3_pilot"))
    parser.add_argument("--questions", type=Path, help="Optional JSON file {question_id: question_text}")
    parser.add_argument("--max-output-tokens", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show-prompts", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.repetitions < 1 or args.max_output_tokens < 100:
        parser.error("--repetitions must be >= 1 and --max-output-tokens must be >= 100")
    questions = check_questions(json.loads(args.questions.read_text(encoding="utf-8")) if args.questions else QUESTIONS)
    if args.self_test:
        self_test()
        return
    if args.show_prompts:
        for profile in PROFILES:
            print(f"\n===== {profile} =====\n{prompt_for(profile)}\n")
    print(f"Planned: {len(PROFILES)} profiles x {args.repetitions} rounds x {len(questions)} questions = "
          f"{len(PROFILES)*args.repetitions*len(questions)} API calls")
    if args.dry_run:
        print("DRY RUN: no API calls made")
        return
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY not set in this PowerShell session. Set it without printing or sharing it.")
    try:
        from openai import OpenAI
        import httpx
    except ImportError as exc:
        raise SystemExit("Install dependencies using: python -m pip install -U openai httpx") from exc
    # Inject legacy httpx transport to avoid the user's prior Conda/httpx2
    # decompression TypeError: process() takes no keyword arguments.
    with httpx.Client(headers={"Accept-Encoding": "identity"}, timeout=90.0) as transport:
        client = OpenAI(http_client=transport)
        run(client, args, questions)


if __name__ == "__main__":
    main()
