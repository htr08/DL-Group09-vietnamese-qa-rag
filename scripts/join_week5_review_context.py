#!/usr/bin/env python3
"""Join minimal review labels to the pinned dataset in a private external directory."""
import argparse, csv, json, subprocess, hashlib, zipfile
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--labels',type=Path,default=Path('data/week5_review_labels_270.csv'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--evidence',type=Path,help='Use the SHA-verified original evidence ZIP instead of downloading the pinned dataset')
    a=p.parse_args(); out=a.out.resolve()
    root=Path(subprocess.check_output(['git','rev-parse','--show-toplevel'],text=True).strip()).resolve()
    if out==root or root in out.parents: raise SystemExit('Output must be outside the repository')
    if out.exists(): raise SystemExit('Refusing to overwrite existing output')
    if a.evidence:
        if hashlib.sha256(a.evidence.read_bytes()).hexdigest()!='dbf2eba7a3f46899ed1b10db8263c80044a0cbe962129fcf5af0da9e561edb47': raise SystemExit('Evidence archive checksum mismatch')
        with zipfile.ZipFile(a.evidence) as z:
            rows=[json.loads(l) for l in z.read('results/phobert_per_question.jsonl').decode('utf-8').splitlines() if l.strip()]
        print('Loaded SHA-verified evidence.')
    else:
        from datasets import load_dataset
        rows=load_dataset('taidng/UIT-ViQuAD2.0',revision='406f09a45cc106a8f7b7fd0c25078883fe58cb1f',split='validation')
        print('Loaded pinned Hugging Face revision.')
    data={str(r['id']):r for r in rows}
    if len(data)!=3814 or len(rows)!=3814: raise SystemExit('Dataset ID count mismatch')
    with a.labels.open(encoding='utf-8-sig',newline='') as f: labels=list(csv.DictReader(f))
    if len(labels)!=270 or len({r['question_id'] for r in labels})!=270: raise SystemExit('Review ID count mismatch')
    if not all(r['question_id'] in data for r in labels): raise SystemExit('Missing review ID')
    if not all('answers' in data[r['question_id']] or 'gold_answers' in data[r['question_id']] for r in labels): raise SystemExit('Missing reference answers')
    fields=list(labels[0])+['question','context','gold_answers_json']
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for label in labels:
            row=data[label['question_id']]
            w.writerow({**label,'question':row['question'],'context':row['context'],'gold_answers_json':json.dumps(row.get('answers',row.get('gold_answers')),ensure_ascii=False)})
    print('PASS: 270 IDs joined. Keep this file private and outside Git.')
if __name__=='__main__': main()
