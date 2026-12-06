"""Rebuild metric groups from per-image measurements without model dependencies."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

METRICS = ('absrel', 'delta1', 'ratio', 'scaled_absrel', 'scaled_delta1')


def aggregate(path):
    groups = defaultdict(list)
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            groups[(row['model'], row['zoom'])].append(row)
    result = {}
    for (model, zoom), rows in groups.items():
        base = {r['index']: float(r['ratio']) for r in groups[(model, '1.0')]}
        if len(base) != len(rows) or {r['index'] for r in rows} != set(base):
            raise ValueError(f'Unpaired or duplicate observations: {model}, {zoom}')
        values = {key: statistics.mean(float(r[key]) for r in rows) for key in METRICS}
        values['zoom_shift'] = statistics.median(float(r['ratio']) / base[r['index']] for r in rows)
        result.setdefault(model, {})[zoom] = values
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=Path(__file__).resolve().parent / 'results')
    parser.add_argument('--check', action='store_true', help='compare against summary.json')
    args = parser.parse_args()
    groups = aggregate(args.directory / 'per_image.csv')
    if args.check:
        expected = json.loads((args.directory / 'summary.json').read_text())['groups']
        if groups.keys() != expected.keys():
            raise SystemExit('Model groups differ')
        for model, zooms in groups.items():
            if zooms.keys() != expected[model].keys():
                raise SystemExit(f'Zoom groups differ for {model}')
            for zoom, values in zooms.items():
                for key, value in values.items():
                    if abs(value - expected[model][zoom][key]) > 1e-12:
                        raise SystemExit(f'Mismatch: {model} {zoom} {key}: {value} vs {expected[model][zoom][key]}')
        print('All aggregate metrics match summary.json (absolute tolerance 1e-12).')
    else:
        print(json.dumps(groups, indent=2))


if __name__ == '__main__':
    main()
