#!/usr/bin/env python3
"""Matched-pair LLM tutor evaluation for Tovey Ch. 4: plan, run, judge, report.

Uses the OpenAI Responses API via standard library HTTP, avoiding the older
httpx Content-Encoding issue encountered on one Windows environment.

No API calls in `plan`, `report`, or the unit tests.
"""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TUTORS = ("standard", "baseline", "improved")
STUDENTS = ("Novice", "Intermediate", "Proficient")
API_ENDPOINT = "https://api.openai.com/v1/responses"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path, obj):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()


def jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tutor_prompt(name):
    if name == "standard":
        return None  # genuinely no tutor-specific instructions
    return (ROOT / "prompts" / "tutors" / f"{name}.txt").read_text(encoding="utf-8").strip()


def student_prompt(profile):
    return (ROOT / "prompts" / "students" / f"{profile.lower()}_improved_tutoring.txt").read_text(encoding="utf-8").strip()


def materials_hashes():
    result = {}
    for name in TUTORS:
        result[f"tutor:{name}"] = sha(tutor_prompt(name) or "")
    for p in STUDENTS:
        result[f"student:{p}"] = sha(student_prompt(p))
    for p in ("exercises.json", "rubric.json"):
        result[p] = sha((ROOT / p).read_text(encoding="utf-8"))
    return result


def make_jobs(repetitions=3, seed=42, exercises=None, profiles=None):
    rng = random.Random(seed)
    exes = [ex for ex in load_json(ROOT / "exercises.json") if exercises is None or ex["id"] in exercises]
    profiles = tuple(profiles or STUDENTS)
    if not exes:
        raise ValueError("No exercises matched your selection")
    if not profiles or any(p not in STUDENTS for p in profiles):
        raise ValueError("Unknown or empty student profile")
    seeds = [(p, ex, r) for r in range(1, repetitions + 1) for ex in exes for p in profiles]
    rng.shuffle(seeds)
    jobs = []
    for profile, exercise, repetition in seeds:
        tutor_order = list(TUTORS)
        rng.shuffle(tutor_order)
        for tutor in tutor_order:
            initial_id = f"{exercise['id']}__{profile}__r{repetition}"
            jobs.append({"trial_id": f"{initial_id}__{tutor}", "initial_id": initial_id,
                         "exercise_id": exercise["id"], "difficulty": exercise["difficulty"],
                         "profile": profile, "repetition": repetition, "tutor": tutor})
    return jobs


class APIError(RuntimeError):
    pass


class APIClient:
    """Raw Responses HTTP client; no SDK dependencies, never logs credentials."""
    def __init__(self, api_key=None, endpoint=API_ENDPOINT):
        self.key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.key:
            raise APIError("OPENAI_API_KEY is missing; set it locally in PowerShell.")
        self.endpoint = endpoint

    def complete(self, *, model, messages, instructions=None, max_output_tokens=4000, schema=None):
        payload = {"model": model, "input": messages, "max_output_tokens": max_output_tokens, "store": False}
        if instructions:
            payload["instructions"] = instructions
        if schema is not None:
            payload["text"] = {"format": {"type": "json_schema", "name": "tutor_eval", "strict": True, "schema": schema}}
        for attempt in range(4):
            req = urllib.request.Request(self.endpoint,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), method="POST",
                headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json",
                         "Accept-Encoding": "identity"})
            try:
                with urllib.request.urlopen(req, timeout=160) as r:
                    result = json.loads(r.read().decode("utf-8"))
                if result.get("status") not in (None, "completed"):
                    raise APIError(f"Incomplete response ({result.get('status')}): {result.get('incomplete_details')}")
                chunks = []
                for entry in result.get("output", []):
                    if entry.get("type") == "message":
                        chunks.extend(c["text"] for c in entry.get("content", []) if c.get("type") == "output_text" and isinstance(c.get("text"), str))
                answer = "\n".join(chunks).strip()
                if not answer:
                    raise APIError("Empty response; consider raising --max-output-tokens")
                return {"text": answer, "model": result.get("model", model),
                        "response_id": result.get("id"), "usage": result.get("usage") or {}}
            except urllib.error.HTTPError as exc:
                # No token in the error, but restrict output size for safety.
                msg = exc.read().decode("utf-8", "replace")[:450]
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 3:
                    raise APIError(f"API HTTP {exc.code}: {msg}") from exc
            except urllib.error.URLError as exc:
                if attempt == 3:
                    raise APIError(f"Network error: {exc}") from exc
            time.sleep(min(2 ** attempt, 8))
        raise APIError("No API response")


def initial_message(client, profile, exercise, model, max_output_tokens):
    """One shared initial student attempt per (exercise, profile, repetition)."""
    req = (f"Mathematics exercise: {exercise['statement']}\n\n"
           "You are about to ask a tutor for help with this exercise. Write the first "
           "message you would genuinely send to the tutor, including your current reasoning "
           "or what you have tried. Solve it if it is straightforward for you; otherwise "
           "explain where you are stuck. Do not mention your assigned profile.")
    result = client.complete(model=model, instructions=student_prompt(profile),
                             messages=[{"role": "user", "content": req}], max_output_tokens=max_output_tokens)
    return {"text": result["text"], "usage": result["usage"], "response_id": result["response_id"]}


def tutor_messages(turns):
    return [{"role": "user" if t["speaker"] == "student" else "assistant", "content": t["text"]} for t in turns]


def student_messages(exercise, turns):
    # From the student's perspective: tutor speaks as user; student speaks as assistant.
    history = [{"role": "user", "content": "You are interacting with your tutor about this exercise: " + exercise["statement"]}]
    history += [{"role": "assistant" if t["speaker"] == "student" else "user", "content": t["text"]} for t in turns]
    return history


def expects_response(text):
    # A non-query tutor answer (e.g. a full Standard LLM solution) can terminate.
    if "?" in text:
        return True
    # Detect an imperative in the last sentence, not incidental words in a full proof.
    final = re.split(r"(?<=[.!])\s+", text.strip())[-1].strip()
    return bool(re.match(r"^(?:please\s+|now\s+|next,?\s+|could you\s+)?(?:try|show|prove|find|explain|construct|consider|describe|check|give|write|think|continue)\b", final, re.I))


def dialogue(client, job, exercise, first, tutor_model, student_model, turns_limit, max_output_tokens):
    start = (f"I'm working on this exercise: {exercise['statement']}\n\n"
             f"My current thinking: {first['text']}")
    turns = [{"speaker": "student", "text": start}]
    usage = []
    stop_reason = "turn_limit"
    for _ in range(turns_limit):
        t = client.complete(model=tutor_model, instructions=tutor_prompt(job["tutor"]),
                            messages=tutor_messages(turns), max_output_tokens=max_output_tokens)
        turns.append({"speaker": "tutor", "text": t["text"]})
        usage.append({"speaker": "tutor", "usage": t["usage"], "response_id": t["response_id"]})
        if not expects_response(t["text"]):
            stop_reason = "tutor_no_invitation"
            break
        s = client.complete(model=student_model, instructions=student_prompt(job["profile"]),
                            messages=student_messages(exercise, turns), max_output_tokens=max_output_tokens)
        turns.append({"speaker": "student", "text": s["text"]})
        usage.append({"speaker": "student", "usage": s["usage"], "response_id": s["response_id"]})
    return {**job, "exercise": exercise["statement"], "turns": turns,
            "stop_reason": stop_reason, "usage": usage}


def judge_schema(rubric):
    item = {"type": "object", "additionalProperties": False,
            "properties": {"score": {"type": ["integer", "null"]},
                           "rationale": {"type": "string"},
                           "evidence_turns": {"type": "array", "items": {"type": "integer"}}},
            "required": ["score", "rationale", "evidence_turns"]}
    return {"type": "object", "additionalProperties": False,
            "properties": {"scores": {"type": "object", "additionalProperties": False,
                                      "properties": {k: item for k in rubric}, "required": list(rubric)},
                           "proof_status": {"type": "string", "enum": ["valid", "invalid", "incomplete", "not_attempted"]},
                           "transfer_outcome": {"type": "string", "enum": ["independent", "assisted", "failed", "not_tested"]},
                           "notes": {"type": "string"}},
            "required": ["scores", "proof_status", "transfer_outcome", "notes"]}


JUDGE_RULES = """You are an independent evaluator of a MATHEMATICS TUTORING CONVERSATION.
Judge only the observable dialogue and the supplied six-criterion rubric.
You are blinded to tutor identity and to student-profile label. Do not guess them.
Score each criterion 0, 1, 2, or null (not applicable). Give a short evidence-based rationale
and refer to 1-indexed transcript turns. Do not substitute an unobserved behavior for evidence.
If the student is never persistently stuck, remediation is N/A, not zero.
If the original problem is not completed, transfer assessment is N/A.
If the original proof is complete and the tutor has a chance to check transfer but does not, score 0.
A proof already supplied by the STUDENT must not be misclassified as tutor solution leakage.
Check mathematical validity rather than trusting the student's or tutor's assertions.
Do not reward verbosity. This is simulation quality, NOT evidence of actual student learning.
"""


def evaluate(client, rec, model, rubric):
    anonymous = {"exercise": rec["exercise"], "rubric": rubric,
                 "dialogue": [{"turn": idx, **t} for idx, t in enumerate(rec["turns"], 1)]}
    answer = client.complete(model=model, instructions=JUDGE_RULES,
                             messages=[{"role": "user", "content": json.dumps(anonymous, ensure_ascii=False)}],
                             schema=judge_schema(rubric), max_output_tokens=6000)
    j = json.loads(answer["text"])
    if set(j["scores"]) != set(rubric):
        raise ValueError("Judge did not cover all six rubric items")
    for v in j["scores"].values():
        if v["score"] not in (0, 1, 2, None):
            raise ValueError("Judge emitted invalid score")
        if any(i < 1 or i > len(rec["turns"]) for i in v["evidence_turns"]):
            raise ValueError("Judge evidence turn out of range")
    return j, answer


def parse_jobs(args):
    exercises = args.exercises if getattr(args, "exercises", None) else None
    profiles = args.profiles if getattr(args, "profiles", None) else None
    return make_jobs(args.repetitions, args.seed, exercises, profiles)


def command_plan(args):
    jobs = parse_jobs(args)
    unique_initial = len(set(x["initial_id"] for x in jobs))
    upper = len(jobs) * args.max_tutor_turns * 2 + unique_initial
    print(f"Plan: {len(jobs)} tutor conversations; {unique_initial} paired initial student messages")
    print(f"3 tutors × {len(set(x['profile'] for x in jobs))} profiles × {len(set(x['exercise_id'] for x in jobs))} exercises × {args.repetitions} repetitions")
    print(f"Upper bound for tutor+student API calls at {args.max_tutor_turns} tutor turns: {upper}; plus one judgment per conversation if requested.")
    print("Actual calls can be fewer if a tutor stops early. No API calls have been made.")
    for j in jobs[:min(len(jobs), 6)]:
        print("  ", j["trial_id"])


def current_config(args):
    return {"experiment": "Tovey chapter 4, matched initial attempts, 3 tutors × 3 student profiles × 3 exercises",
            "repetitions": args.repetitions, "seed": args.seed, "exercises_filter": args.exercises,
            "profiles_filter": args.profiles, "tutor_model": args.tutor_model,
            "student_model": args.student_model, "max_tutor_turns": args.max_tutor_turns,
            "max_output_tokens": args.max_output_tokens, "materials_sha256": materials_hashes(),
            "first_message_policy": "One V4 student attempt is shared among the three tutor conditions for matched profile/exercise/repetition", 
            "student_prompt_policy": "V4 mathematical boundaries preserved; minimal assessment→tutoring wording adaptation. Compare prompts/students/*_v4_assessment.txt and *_improved_tutoring.txt."}


def command_run(args, client=None):
    jobs = parse_jobs(args)
    if len(jobs) > 9 and args.max_jobs is None and not getattr(args, 'allow_full_run', False):
        raise ValueError(f"This plan has {len(jobs)} potentially expensive conversations. "
                         "First run `plan`; then use --allow-full-run to authorize the entire batch, "
                         "or --max-jobs 3 to limit this invocation.")
    directory = Path(args.output)
    directory.mkdir(parents=True, exist_ok=True)
    desired = current_config(args)
    configpath = directory / "config.json"
    if configpath.exists():
        if load_json(configpath) != desired:
            raise ValueError("Existing run config or prompt files differ. Use a fresh --output path, or restore the original material.")
    else:
        save_json(configpath, desired)
    client = client or APIClient()
    initials = {x["initial_id"]: x for x in jsonl(directory / "initial_states.jsonl")}
    previous = {x["trial_id"] for x in jsonl(directory / "conversations.jsonl")}
    exmap = {e["id"]:e for e in load_json(ROOT / "exercises.json")}
    n = 0
    for idx,job in enumerate(jobs,1):
        if job["trial_id"] in previous:
            continue
        if args.max_jobs is not None and n >= args.max_jobs:
            break
        print(f"[{idx}/{len(jobs)}] {job['trial_id']}",flush=True)
        try:
            if job["initial_id"] not in initials:
                first = initial_message(client, job["profile"], exmap[job["exercise_id"]],
                                        args.student_model, args.max_output_tokens)
                entry = {"initial_id": job["initial_id"], "exercise_id": job["exercise_id"],
                         "profile": job["profile"], "repetition": job["repetition"], **first}
                write_jsonl(directory / "initial_states.jsonl", entry)
                initials[job["initial_id"]] = entry
            conv = dialogue(client, job, exmap[job["exercise_id"]], initials[job["initial_id"]],
                            args.tutor_model, args.student_model, args.max_tutor_turns, args.max_output_tokens)
            write_jsonl(directory / "conversations.jsonl", conv)
            previous.add(job["trial_id"])
            n += 1
        except Exception as exc:
            write_jsonl(directory / "errors.jsonl", {"trial_id": job["trial_id"], "error": f"{type(exc).__name__}: {exc}"})
            if args.fail_fast:
                raise
            print(f"  ERROR: {exc}",file=sys.stderr)
    print(f"Saved {n} new conversations; total {len(previous)}/{len(jobs)}. Output: {directory}")


def command_judge(args, client=None):
    directory = Path(args.run_dir)
    records = jsonl(directory / "conversations.jsonl")
    if not records:
        raise ValueError("No conversations.jsonl. Run `run` first.")
    rubric = load_json(ROOT / "rubric.json")
    if load_json(directory / "config.json")["materials_sha256"]["rubric.json"] != materials_hashes()["rubric.json"]:
        raise ValueError("Rubric changed since run! Restore original materials or use a new evaluation.")
    old = {(x["trial_id"],x.get("judge_rep",1)) for x in jsonl(directory / "evaluations.jsonl")}
    client = client or APIClient()
    count = 0
    for rec in records:
        for r in range(1, args.judge_repeats+1):
            if (rec["trial_id"],r) in old:
                continue
            if args.max_jobs is not None and count >= args.max_jobs:
                print(f"Judged {count} new transcripts (limit reached).")
                build_report(directory)
                return
            print("Judging",rec["trial_id"], "rep",r,flush=True)
            try:
                score,raw = evaluate(client,rec,args.judge_model,rubric)
                write_jsonl(directory / "evaluations.jsonl", {"trial_id":rec["trial_id"],
                  "tutor":rec["tutor"],"profile":rec["profile"],"exercise_id":rec["exercise_id"],
                  "difficulty":rec["difficulty"],"repetition":rec["repetition"],
                  "judge_rep":r,"judge_model":args.judge_model,"judgment":score,
                  "usage":raw["usage"],"judge_response_id":raw["response_id"]})
                count += 1
            except Exception as exc:
                write_jsonl(directory/"errors.jsonl", {"trial_id":rec["trial_id"],"judge_rep":r,"error": f"{type(exc).__name__}: {exc}"})
                if args.fail_fast: raise
                print("  ERROR:",exc,file=sys.stderr)
    build_report(directory)
    print(f"Added {count} judgments. Aggregate: {directory/'summary.csv'}")


def build_report(directory):
    directory=Path(directory)
    rows=jsonl(directory/'evaluations.jsonl')
    rubric=load_json(ROOT/'rubric.json')
    flat=[]
    for rec in rows:
        for key in rubric:
            entry=rec['judgment']['scores'][key]
            flat.append({"trial_id":rec['trial_id'],"tutor":rec['tutor'],"profile":rec['profile'],
                         "difficulty":rec['difficulty'],"exercise_id":rec['exercise_id'],
                         "repetition":rec['repetition'],"judge_rep":rec.get('judge_rep',1),
                         "criterion":key,"score":entry['score'],"rationale":entry['rationale'],
                         "evidence_turns":','.join(map(str,entry['evidence_turns']))})
    if not flat:
        print("No evaluations yet; report left empty.")
        return
    path=directory/'scores.csv'
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    totals={}
    for rec in flat:
        for group_name,value in [('all', 'all'),('profile',rec['profile']),('difficulty',rec['difficulty'])]:
            k=(rec['tutor'],group_name,value,rec['criterion'])
            totals.setdefault(k,[]).append(rec['score'])
    agg=[]
    for (t,kind,value,criterion),values in sorted(totals.items()):
        nums=[int(v) for v in values if v is not None]
        agg.append({"tutor":t,"group_by":kind,"group":value,"criterion":criterion,
                    "mean_score":round(statistics.mean(nums),4) if nums else '',
                    "stddev":round(statistics.stdev(nums),4) if len(nums)>1 else '',
                    "n_scored":len(nums),"n_na":len(values)-len(nums)})
    with (directory/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(agg[0]));w.writeheader();w.writerows(agg)
    # Keep criteria separate; do not claim a validated global learning metric.
    txt=['# Tutor evaluation — aggregate scores','',
         'Means computed over observed 0–2 scores; N/A excluded. These results evaluate **simulated** dialogues only.','',
         '| Tutor | Criterion | Mean | n scored | N/A |','|---|---|---:|---:|---:|']
    for a in agg:
        if a['group_by']=='all':
            txt.append(f"| {a['tutor']} | {a['criterion']} | {a['mean_score']} | {a['n_scored']} | {a['n_na']} |")
    (directory/'summary.md').write_text('\n'.join(txt)+'\n',encoding='utf-8')
    print(f"Reported {len(rows)} judgments, {len(agg)} aggregate rows")


def parser():
    root=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawTextHelpFormatter)
    sub=root.add_subparsers(dest='cmd',required=True)
    def shared(p):
        p.add_argument('--repetitions',type=int,default=3)
        p.add_argument('--seed',type=int,default=42)
        p.add_argument('--exercises',nargs='+',choices=[x['id'] for x in load_json(ROOT/'exercises.json')])
        p.add_argument('--profiles',nargs='+',choices=list(STUDENTS))
        p.add_argument('--max-tutor-turns',type=int,default=8)
    p=sub.add_parser('plan',help='Preview jobs and approximate maximum API calls (no API key required)')
    shared(p);p.set_defaults(action=command_plan)
    p=sub.add_parser('run',help='Generate tutor/student conversations')
    shared(p)
    p.add_argument('--output',required=True)
    p.add_argument('--tutor-model',default='gpt-6-luna')
    p.add_argument('--student-model',default='gpt-6-luna')
    p.add_argument('--max-output-tokens',type=int,default=4000)
    p.add_argument('--max-jobs',type=int)
    p.add_argument('--allow-full-run',action='store_true', help='Explicitly authorize >9 dialogues in one invocation')
    p.add_argument('--fail-fast',action='store_true')
    p.set_defaults(action=command_run)
    p=sub.add_parser('judge',help='Blind evaluation with the six-criterion rubric')
    p.add_argument('--run-dir',required=True)
    p.add_argument('--judge-model',default='gpt-6-luna')
    p.add_argument('--judge-repeats',type=int,default=1)
    p.add_argument('--max-jobs',type=int)
    p.add_argument('--fail-fast',action='store_true')
    p.set_defaults(action=command_judge)
    p=sub.add_parser('report',help='Recompute score summaries without API calls')
    p.add_argument('--run-dir',required=True)
    p.set_defaults(action=lambda args:build_report(Path(args.run_dir)))
    return root


def main(argv=None):
    p=parser();args=p.parse_args(argv)
    if getattr(args,'repetitions',1)<1 or getattr(args,'max_tutor_turns',1)<1:
        p.error('Repetitions and max tutor turns must be positive')
    if getattr(args,'max_jobs',None) is not None and args.max_jobs<1:
        p.error('--max-jobs must be at least 1')
    args.action(args)


if __name__=='__main__':
    main()
