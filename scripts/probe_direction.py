"""Build or score a matched, direction-balanced Q1 validation probe."""
import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from score_reveal_facts import classify, clauses, feature_name

pilot = Path('/mnt/shared/gpudoc/runs/factual-balanced-pilot-2c73Fh')
source = Path('/mnt/shared/datasets/reveal-factual-pilot-v1/eval')
labels = {'up': 'rose', 'down': 'fell', 'stable': 'stable'}


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def build(out):
    pools = defaultdict(list)
    for row in rows(source / 'validation.jsonl'):
        if row['task'] == 'Q1':
            for fact in row['reference']['rows']:
                if fact['status'] in labels:
                    pools[fact['status']].append((row, fact))
    rng = random.Random(17)
    count = min(30, *(len(pools[label]) for label in labels))
    assert count > 0
    with (out / 'validation.jsonl').open('x') as stream:
        for label in labels:
            for row, fact in rng.sample(pools[label], count):
                name = feature_name(fact)
                q = (f"Compare the first-half and second-half medians of {name}. "
                     f"Use stable for an absolute change at or below {fact['deadband']} {fact['unit']}. "
                     "Otherwise report the direction. Answer with one word: rose, fell, or stable.")
                item = dict(row, id=row['id'] + '/' + fact['feature'], question=q,
                            answer=labels[label], reference=fact)
                print(json.dumps(item), file=stream)
    shutil.copyfile(source / 'scaler.json', out / 'scaler.json')
    print(count, 'examples per direction')


def score(out):
    refs = {r['id']: r for r in rows(out / 'validation.jsonl')}
    paragraphs = {r['id']: r for r in rows(pilot / 'factual-lora-validation.jsonl')}
    preds = rows(out / 'predictions.jsonl')
    assert len(preds) == len(refs) and {r['id'] for r in preds} == refs.keys()
    counts = defaultdict(Counter)
    for pred in preds:
        r = refs[pred['id']]
        fact = r['reference']
        original = paragraphs[r['id'].rsplit('/', 1)[0]]['prediction']
        guesses = {classify(c, 'Q1') for c in clauses(original, feature_name(fact))} - {None}
        paragraph = labels[next(iter(guesses))] if len(guesses) == 1 else 'unrecognized'
        answer = pred['prediction'].strip().lower().rstrip('.!').strip()
        for mode, guess in [('single', answer), ('paragraph', paragraph)]:
            counts[mode + '/' + r['answer']][guess if guess in labels.values() else 'unrecognized'] += 1
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['build', 'score'])
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    (build if args.mode == 'build' else score)(args.out)
