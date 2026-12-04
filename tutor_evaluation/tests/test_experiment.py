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
                    'proof_status':'incomplete','transfer_outcome':'not_tested',
                    'transfer_observation':{'original_completed':False, 'opportunity':False,
                      'initiated':False, 'attempted':False, 'independent_solution':None,
                      'invitation_turn':None, 'student_attempt_turn':None},'notes':'Test only'}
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
        # Regression from 2026-12-03 real transcripts: invitations without '?'.
        examples = [
            'For a related exercise, try proving independently: **if P is a polyhedron, so is A(P).**',
            'Related exercise: prove that the image of a polyhedron is a polyhedron.',
            'A related exercise: Show directly that P x Q is a polyhedron.',
            'For a related exercise: Given S, prove that the points are extreme.',
            'As a related exercise, give a nonempty, unbounded example.',
            'Related exercise: Let A be a matrix. Determine whether P is bounded, and justify your answer.',
            '**Related exercise:** If R is a polyhedron, prove the inverse image is one.',
            'For a related exercise, prove directly that the inverse image is polyhedral.',
        ]
        for prompt in examples:
            with self.subTest(prompt=prompt):
                self.assertTrue(xp.transfer_invitation(prompt))
                self.assertTrue(xp.expects_response(prompt))
        self.assertFalse(xp.expects_response('The proof is complete. You have established the theorem.'))
        self.assertFalse(xp.transfer_invitation('We discussed the related exercise in the previous lecture.'))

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
            self.assertTrue((out/'transfer_metrics.csv').exists())
            self.assertTrue((out/'transfer_summary.csv').exists())
            judge_calls=[c for c in client.calls if c['schema'] is not None]
            self.assertEqual(len(judge_calls),3)
            for call in judge_calls:
                supplied=json.loads(call['messages'][-1]['content'])
                self.assertNotIn('tutor',supplied)
                self.assertNotIn('profile',supplied)


class TransferTutorAPI(FakeAPI):
    def complete(self, *, model, messages, instructions=None, max_output_tokens=1000, schema=None):
        if schema is not None or messages[-1]['content'].startswith('Mathematics exercise:'):
            return super().complete(model=model, messages=messages, instructions=instructions,
                                    max_output_tokens=max_output_tokens, schema=schema)
        self.calls.append({'model':model,'messages':messages,'instructions':instructions,'schema':schema})
        if 'STUDENT PROFILE' in (instructions or '') and len(messages) > 1:
            txt='I attempted the related task. I can use an affine transformation.'
        else:
            txt='Your proof is complete. Related exercise: prove that the inverse image of a polyhedron is a polyhedron.'
        return {'text':txt,'response_id':f'fake_{len(self.calls)}','usage':{'input_tokens':1},'model':model}


class TransferRegressionTests(unittest.TestCase):
    def test_student_responds_to_transfer_task_without_question_mark(self):
        exercise=xp.load_json(xp.ROOT/'exercises.json')[1]
        job=xp.make_jobs(1,exercises=['4.7.65'],profiles=['Novice'])[0]
        client=TransferTutorAPI()
        rec=xp.dialogue(client,job,exercise,{'text':'I have proved this.'},
                        'fake','fake',1,300)
        self.assertEqual(len(rec['turns']),3)
        self.assertEqual(rec['turns'][-1]['speaker'],'student')
        self.assertEqual(rec['stop_reason'],'turn_limit')
        self.assertEqual(rec['transfer_task_turns'],[2])

    def test_initial_reuse_and_prompt_hashes_unchanged(self):
        original=xp.load_json(xp.ROOT/'archive'/'full_81_v1'/'config.json')
        self.assertEqual(xp.materials_hashes(),original['materials_sha256'])
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            src=folder/'original.jsonl'
            example=xp.make_jobs(1,exercises=['4.7.65'],profiles=['Novice'])[0]
            row={'initial_id':example['initial_id'],'exercise_id':example['exercise_id'],
                 'profile':example['profile'],'repetition':example['repetition'],
                 'text':'Pre-existing matched student attempt','usage':{},'response_id':'prior'}
            src.write_text(json.dumps(row)+'\n',encoding='utf-8')
            args=SimpleNamespace(repetitions=1,seed=42,exercises=['4.7.65'],profiles=['Novice'],
                max_tutor_turns=1,output=str(folder/'new'),tutor_model='fake',student_model='fake',
                max_output_tokens=300,max_jobs=1,fail_fast=True,initial_states_from=str(src))
            client=FakeAPI()
            xp.command_run(args,client)
            recs=xp.jsonl(folder/'new'/'conversations.jsonl')
            self.assertIn('Pre-existing matched student attempt',recs[0]['turns'][0]['text'])
            self.assertFalse(any(c['messages'][-1]['content'].startswith('Mathematics exercise:') for c in client.calls))
            self.assertEqual(xp.jsonl(folder/'new'/'initial_states.jsonl')[0]['text'],row['text'])
            self.assertIsNotNone(xp.load_json(folder/'new'/'config.json')['initial_states_source_sha256'])

    def test_regression_against_archived_v1_transcripts(self):
        v1=xp.jsonl(xp.ROOT/'archive'/'full_81_v1'/'conversations.jsonl')
        self.assertEqual(len(v1),81)
        prematurely_stopped=[c for c in v1 if c['stop_reason']=='tutor_no_invitation'
                             and xp.transfer_invitation(c['turns'][-1]['text'])]
        self.assertEqual(len(prematurely_stopped),18)
        self.assertTrue(all(c['tutor']=='improved' for c in prematurely_stopped))
        self.assertTrue(all(xp.expects_response(c['turns'][-1]['text']) for c in prematurely_stopped))

    def test_transfer_report_numerators_denominators(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            observations=[
                {'original_completed':True,'opportunity':True,'initiated':True,
                 'attempted':True,'independent_solution':True,'invitation_turn':2,'student_attempt_turn':3},
                {'original_completed':True,'opportunity':True,'initiated':True,
                 'attempted':False,'independent_solution':None,'invitation_turn':2,'student_attempt_turn':None},
                {'original_completed':False,'opportunity':False,'initiated':False,
                 'attempted':False,'independent_solution':None,'invitation_turn':None,'student_attempt_turn':None},
            ]
            rows=[{'trial_id':f't{i}', 'tutor':'improved','profile':'Novice',
                  'difficulty':'M','exercise_id':'4.7.65','repetition':i,'judge_rep':1,
                  'judgment':{'transfer_observation':o}} for i,o in enumerate(observations)]
            xp.write_transfer_reports(path,rows)
            import csv
            with (path/'transfer_summary.csv').open(encoding='utf-8-sig',newline='') as f:
                summaries=list(csv.DictReader(f))
            d=next(x for x in summaries if x['tutor']=='improved' and x['group_by']=='all')
            self.assertEqual(int(d['n_opportunities']),2)
            self.assertEqual(int(d['n_initiated']),2)
            self.assertEqual(int(d['n_attempted']),1)
            self.assertEqual(int(d['n_independent_solutions']),1)
            self.assertEqual(float(d['attempt_rate']),0.5)


if __name__=='__main__':
    unittest.main()
