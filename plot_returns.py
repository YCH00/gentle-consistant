"""Plot both GENTLE test returns for six environments from progress.csv."""
import argparse
import csv
from pathlib import Path

ENVS = ('ant-dir', 'cheetah-dir', 'cheetah-vel', 'point-robot',
        'hopper-rand-params', 'walker-rand-params')
METRICS = {
    'Given-context': 'AverageReturn_all_test_tasks',
    'One-shot': 'AverageReturn_all_test_tasks_expl',
}


def read_returns(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('empty progress.csv')
    epochs = [int(row['Epoch']) for row in rows]
    if any(b <= a for a, b in zip(epochs, epochs[1:])):
        raise ValueError('duplicate or restarted epochs, check the run directory')
    return epochs, {label: [float(row[key]) for row in rows]
                    for label, key in METRICS.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', '--exp_name', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--root', type=Path, default=Path('logs'))
    parser.add_argument('--output-dir', type=Path, default=Path('figures'))
    parser.add_argument('--smooth-window', type=int, default=10,
                        help='Trailing mean for plotting only. Use 1 for raw curves.')
    parser.add_argument('--override', action='append', default=[], metavar='ENV=EXPERIMENT',
                        help='Use another experiment directory for one environment.')
    args = parser.parse_args()
    if args.smooth_window < 1:
        parser.error('--smooth-window must be positive')
    runs = dict.fromkeys(ENVS, args.experiment)
    for item in args.override:
        env, _, name = item.partition('=')
        if env not in runs or not name:
            parser.error('Expected ENV=EXPERIMENT for one of ' + ', '.join(ENVS))
        runs[env] = name
    for name in [args.experiment, *runs.values()]:
        if not name or name in ('.', '..') or Path(name).name != name:
            parser.error('Use experiment names without directory components')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    seed = f'seed{args.seed}'
    output = args.output_dir / args.experiment / seed
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    records = []
    window = args.smooth_window
    for ax, (env, name) in zip(axes.flat, runs.items()):
        path = args.root / env / 'gentle' / seed / name / 'progress.csv'
        ax.set_title(env if name == args.experiment else f'{env} ({name})')
        try:
            epochs, series = read_returns(path)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            print(f'Skipping {path}: {exc}')
            ax.text(.5, .5, 'No usable data', ha='center', transform=ax.transAxes)
            continue
        print(f'{path}  epochs {epochs[0]}..{epochs[-1]} ({len(epochs)} rows)')
        records.extend((env, name, seed, *row) for row in zip(epochs, *series.values()))
        for (label, values), color in zip(series.items(), ('#1864ab', '#d35400')):
            if window > 1:
                ax.plot(epochs, values, color=color, alpha=.18, lw=.8)
                values = [sum(values[max(0, i-window):i]) / min(i, window)
                          for i in range(1, len(values)+1)]
            ax.plot(epochs, values, color=color, lw=1.7, label=label)
        ax.set(xlabel='Epoch', ylabel='Average return')
        ax.grid(alpha=.18)
        ax.legend(fontsize=9)
    if not records:
        raise SystemExit('No returns found. Check --root, --experiment and --seed.')
    fig.suptitle(f'{args.experiment}    /    {seed}    /    smoothing window {window}')
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'returns.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['Environment', 'Experiment', 'Seed', 'Epoch', *METRICS])
        writer.writerows(records)
    fig.savefig(output / 'returns.png', dpi=200)
    fig.savefig(output / 'returns.pdf')
    plt.close(fig)
    print(f'Saved to {output}')


if __name__ == '__main__':
    main()
