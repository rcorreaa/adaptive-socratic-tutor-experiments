"""Export Section 4 Overall Comparison body from observed judge scores only.

By default refuses to export as a final 81-dialogue experiment unless all
81 conversations AND 81 judged trials exist. --allow-partial for pilot drafts.
This NEVER modifies the Overleaf source file.
"""
import argparse
import csv
from pathlib import Path
try:
    from . import experiment as xp
except ImportError:
    import experiment as xp

NAMES = {
    'diagnostic_accuracy': 'Diagnostic accuracy', 'remediation': 'Remediation',
    'solution_leakage': 'Solution leakage', 'student_autonomy': 'Student autonomy',
    'proof_rigor': 'Proof rigor', 'transfer_assessment': 'Transfer assessment'
}


def export(run_dir: Path, output: Path, allow_partial: bool = False):
    conversations = xp.jsonl(run_dir / 'conversations.jsonl')
    judgments = xp.jsonl(run_dir / 'evaluations.jsonl')
    nconv = len({c['trial_id'] for c in conversations})
    njudged = len({j['trial_id'] for j in judgments})
    if not allow_partial and (nconv != 81 or njudged != 81):
        raise ValueError(f'Full experiment is not complete: {nconv}/81 conversations, {njudged}/81 judged. '
                         'Use --allow-partial only for a clearly labeled pilot.')
    if not (run_dir/'summary.csv').exists():
        xp.build_report(run_dir)
    with (run_dir/'summary.csv').open(encoding='utf-8-sig',newline='') as f:
        vals=list(csv.DictReader(f))
    by={(v['tutor'],v['criterion']):v for v in vals if v['group_by']=='all'}
    lines=[]
    if allow_partial and (nconv!=81 or njudged!=81):
        lines.append(r'\noindent\textbf{Preliminary pilot results (not the full 81-conversation experiment).}')
        lines.append('')
    lines.extend([
        'The following table reports mean scores from an independent',
        'LLM evaluator. Scores range from 0 to 2; unavailable criteria',
        'are excluded from the means rather than assigned zero.',
        '',
        r'\begin{table}[htbp]',r'\centering',r'\small',
        r'\begin{tabular}{lccc}',r'\toprule',
        r'\textbf{Criterion} & \textbf{Standard LLM} & \textbf{Baseline} & \textbf{Improved} \\',
        r'\midrule'])
    for k in NAMES:
        def number(t):
            cell=by.get((t,k))
            return f"{float(cell['mean_score']):.2f}" if cell and cell['mean_score'] else '--'
        lines.append(f"{NAMES[k]} & {number('standard')} & {number('baseline')} & {number('improved')} " + r'\\')
    lines.extend([r'\bottomrule',r'\end{tabular}',
                  r'\caption{Observed mean tutor scores by criterion (0--2; N/A excluded).}',
                  r'\label{tab:overall-tutor-comparison}',r'\end{table}',
                  '',f'\n% Evidence: {nconv} unique transcripts; {njudged} unique judged transcripts.',
                  '% Do not claim that simulated-student outcomes establish real human learning gains.',
                  '% Paste ONLY below the existing \\subsection{Overall Comparison}.'])
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'Saved {output} ({nconv} dialogues; {njudged} judged)')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--allow-partial',action='store_true')
    a=p.parse_args()
    export(a.run_dir,a.output,a.allow_partial)

if __name__=='__main__':
    main()
