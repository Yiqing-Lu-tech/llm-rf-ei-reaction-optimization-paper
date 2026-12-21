"""Build the three reaction input layouts from verified EDBO CSVs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_benchmarks import ROOT, SOURCES, verify


REACTIONS = {
    'edbo_aryl': ['Aryl_halide_SMILES', 'Additive_SMILES', 'Base_SMILES', 'Ligand_SMILES'],
    'edbo_direct': ['Base_SMILES', 'Ligand_SMILES', 'Solvent_SMILES', 'Concentration', 'Temp_C'],
    'edbo_direct_ext': ['Base_SMILES', 'Ligand_SMILES', 'Solvent_SMILES', 'Concentration', 'Temp_C'],
}


def prepare(task, root):
    source = SOURCES[task]
    raw = root / source['path']
    verify(raw, source['sha256'])
    fields = REACTIONS[task]
    pool = pd.read_csv(raw)[fields + ['yield']]
    if len(pool) != source['candidates']:
        raise ValueError(f'{task}: unexpected candidate count {len(pool)}')

    # The archived train/test files use a fixed ten-row setup split.
    # The optimizers draw their paired initial observations from the test pool per seed.
    setup = np.sort(np.random.default_rng(0).choice(len(pool), 10, replace=False))
    train = pool.iloc[setup]
    test = pool.drop(index=setup)
    options = {field: sorted({str(value) for value in pool[field].dropna().unique()}) for field in fields}

    output = root / 'paper_datasets' / task
    output.mkdir(parents=True, exist_ok=True)
    tables = {'searchspace': pool, 'train': train, 'test': test, 'test_features': test[fields]}
    paths = {name: output / f'{task}_{name}.csv' for name in tables}
    options_path = output / 'options.json'
    for path in (*paths.values(), options_path):
        if path.exists():
            raise FileExistsError(f'Existing input would be replaced: {path}')
    for name, table in tables.items():
        table.to_csv(paths[name], index=False)
    options_path.write_text(json.dumps(options, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'{task}: pool={len(pool)}, train={len(train)}, test={len(test)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=list(REACTIONS), default=list(REACTIONS))
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    for task in args.datasets:
        prepare(task, args.root)


if __name__ == '__main__':
    main()
