"""Split a gzip CSV into independently readable parts, preserving row order."""
import argparse
import csv
import gzip
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('input', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--rows', type=int, default=1_500_000)
    a = p.parse_args()
    if a.rows < 1:
        p.error('--rows must be positive')
    a.output.mkdir(parents=True, exist_ok=True)
    if list(a.output.glob('pairs-*.csv.gz')):
        p.error('Output parts already exist')
    with gzip.open(a.input, 'rt', newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        out = None
        try:
            for i, row in enumerate(reader):
                if i % a.rows == 0:
                    if out:
                        out.close()
                    out = gzip.open(a.output / f'pairs-{i // a.rows:03d}.csv.gz', 'wt', newline='', compresslevel=6)
                    writer = csv.writer(out)
                    writer.writerow(header)
                writer.writerow(row)
        finally:
            if out:
                out.close()


if __name__ == '__main__':
    main()
