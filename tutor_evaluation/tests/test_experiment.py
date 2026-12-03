"""Offline regression tests. No real OpenAI calls or costs."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tutor_evaluation import experiment as xp


class FakeAPI:
    def __init__(self):
        self.calls=[]
    def complete(self, *, model, messages, instructions=None, max_output_tokens=1000, schema=None):
        self.calls.append({'model':model,'messages':messages,'instructions':instructions,'schema':schema})
        if schema is not None:
            output={'scores':{k:{'score':2,'rationale':'Evidence in conversation','evidence_turns':[2]} for k in xp.load_json(xp.ROOT/'rubric.json')},
                    'proof_status':'incomplete','transfer_outcome':'not_tested','notes':'Test only'}
            txt=json.dumps(output)
        elif messages[-1]['content'].startswith('Mathematics exercise:'):
            txt='I can try a simple example first.'
        elif messages[-1]['role']=='user' and 'What do you think?' in messages[-1]['content']:
            txt='I understand this case but am not sure how to generalize.'
        elif instructions and 'You are a university student' in instructions and len(messages)>1:
            txt='I want to think about a simple case.'
        else:
            txt='What do you think?'
        return {'text':txt,'response_id':f'fake_{len(self.calls)}','usage':{'input_tokens':1},'model':model}


class ExperimentTests(unittest.TestCase):
    def test_exact_3x3x3x3(self):
        jobs=xp.make_jobs(repetitions=3,seed=42)
        self.assertEqual(len(jobs),81)
        self.assertEqual(len(set(j['trial_id'] for j in jobs)),81)
        seeds={}
        for j in jobs:
            seeds.setdefault(j['initial_id'],set()).add(j['tutor'])
        self.assertEqual(len(seeds),27)
        self.assertTrue(all(s==set(xp.TUTORS) for s in seeds.values()))
        self.assertEqual(jobs, xp.make_jobs(repetitions=3,seed=42))

    def test_v4_boundaries_and_tutor_prompts(self):
        for p in xp.STUDENTS:
            txt=xp.student_prompt(p)
            self.assertIn('strict limit',txt)
            self.assertIn('working on a mathematics exercise with a tutor',txt)
            self.assertIn('STUDENT PROFILE',txt)
        self.assertIsNone(xp.tutor_prompt('standard'))
        self.assertIn('PROHIBITIONS',xp.tutor_prompt('baseline'))
        self.assertIn('SESSION START',xp.tutor_prompt('improved').upper())

    def test_no_false_question_on_full_proof(self):
        self.assertFalse(xp.expects_response('We prove this via the definition. The set is polyhedral.'))
        self.assertTrue(xp.expects_response('What have you tried?'))
        self.assertTrue(xp.expects_response('Correct. Now show the other inclusion.'))

    def test_exercise_citations(self):
        es=xp.load_json(xp.ROOT/'exercises.json')
        self.assertEqual([e['id'] for e in es],['4.7.8','4.7.65','4.7.74'])
        self.assertEqual([e['book_category'] for e in es],['E','M','D'])

    def test_run_resume_and_blind_judge(self):
        client=FakeAPI()
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(repetitions=1,seed=11,exercises=['4.7.65'],profiles=['Novice'],
                max_tutor_turns=2,output=str(Path(tmp)/'demo'),tutor_model='fake',student_model='fake',
                max_output_tokens=300,max_jobs=2,fail_fast=True)
            xp.command_run(args,client)
            out=Path(args.output)
            self.assertEqual(len(xp.jsonl(out/'initial_states.jsonl')),1)
            self.assertEqual(len(xp.jsonl(out/'conversations.jsonl')),2)
            args.max_jobs=2
            xp.command_run(args,client)
            self.assertEqual(len(xp.jsonl(out/'initial_states.jsonl')),1)
            records=xp.jsonl(out/'conversations.jsonl')
            self.assertEqual(len(records),3)
            self.assertEqual(len(set(r['tutor'] for r in records)),3)
            self.assertEqual(len(set(r['turns'][0]['text'] for r in records)),1)
            jargs=SimpleNamespace(run_dir=args.output,judge_model='fake',judge_repeats=1,max_jobs=None,fail_fast=True)
            xp.command_judge(jargs,client)
            self.assertEqual(len(xp.jsonl(out/'evaluations.jsonl')),3)
            xp.command_judge(jargs,client)
            self.assertEqual(len(xp.jsonl(out/'evaluations.jsonl')),3)
            self.assertTrue((out/'summary.csv').exists())
            judge_calls=[c for c in client.calls if c['schema'] is not None]
            self.assertEqual(len(judge_calls),3)
            for call in judge_calls:
                supplied=json.loads(call['messages'][-1]['content'])
                self.assertNotIn('tutor',supplied)
                self.assertNotIn('profile',supplied)


if __name__=='__main__':
    unittest.main()
