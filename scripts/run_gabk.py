import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description='Train GABK and evaluate grouped calibration on nine VWAP markets.')
    parser.add_argument('--seed', type=int, default=0, help='Random seed (default: 0)')
    parser.add_argument('--icap', type=Path, help='Authorized ICAP JSON (default: data/icap_systems.json)')
    args = parser.parse_args()
    from gabk.train import train
    from gabk.evaluate import evaluate

    try:
        pred, annual = train(args.seed, args.icap)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    out = ROOT / 'outputs' / f'seed_{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'predictions.csv.gz'
    pred.to_csv(path, index=False)
    try:
        metrics, groups = evaluate(path, annual)
    except ValueError as exc:
        parser.error(str(exc))
    metrics.to_csv(out / 'metrics.csv', index=False)
    groups.to_csv(out / 'groups.csv', index=False)
    print(metrics.to_string(index=False))
    print(out)


if __name__ == '__main__':
    main()
