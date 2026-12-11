"""Generate separate validation/test plans with explicit NONE windows."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from common import LABELS


def build_plan(participant: str, modality: str, split: str, seed: int,
               repeats: int, none_count: int) -> dict:
    seq = list(LABELS) * repeats + ['NONE'] * none_count
    random.Random(repr((seed, split, participant, modality))).shuffle(seq)
    return dict(
        participant=participant,
        modality=modality,
        split=split,
        seed=seed,
        trials=[dict(trial_id=f'{split}-{participant}-{modality}-{i:04d}', expected=code)
                for i, code in enumerate(seq, 1)],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'plans')
    parser.add_argument('--participants', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--none', type=int, default=6)
    parser.add_argument('--seed', type=int, default=261)
    parser.add_argument('--split', choices=('validation', 'test'), default='test')
    args = parser.parse_args()
    if not 1 <= args.participants <= 100 or not 1 <= args.repeats <= 1000 or not 0 <= args.none <= 1000:
        parser.error('Invalid counts')
    args.out.mkdir(parents=True, exist_ok=True)
    for modality in ('voice', 'gesture'):
        for n in range(1, args.participants + 1):
            participant = f'P{n:02d}'
            plan = build_plan(participant, modality, args.split, args.seed, args.repeats, args.none)
            target = args.out / f'{args.split}_{participant}_{modality}.json'
            target.write_text(json.dumps(plan, indent=2), encoding='utf-8')
            print(target)


if __name__ == '__main__':
    main()
