import argparse
import sys
from collections.abc import Sequence
from contextlib import redirect_stdout
from pathlib import Path


def main(argv: Sequence[str] | None = None) -> int:
    """
    Dispatch the dataset, training and export commands.

    :param argv: command-line arguments, defaulting to sys.argv
    :return: process exit code
    """
    parser = argparse.ArgumentParser(prog='lichessbot', description='Train neural chess models.')
    commands = parser.add_subparsers(dest='command')
    prepare = commands.add_parser('transform', help='Build a training dataset from raw games')
    prepare.add_argument('--source', choices=['games'], default='games')
    prepare.add_argument('--input', type=Path)
    prepare.add_argument('--out', type=Path, required=True)
    prepare.add_argument('--max-games', type=int)
    fit = commands.add_parser('train', help='Train a network and register it in MLflow')
    fit.add_argument('--config', type=Path, default=Path('configs/cnn_shallow.yaml'))
    fit.add_argument('--resume', metavar='RUN_ID')
    deploy = commands.add_parser('export', help='Export the latest saved checkpoint from an MLflow run')
    deploy.add_argument('--run', required=True, metavar='RUN_ID')
    deploy.add_argument('--out', type=Path, default=Path('deploy'))

    args = parser.parse_args(argv)
    try:
        if args.command == 'transform':
            from lichessbot.games import GamesConfig, transform_games  # noqa: PLC0415 - load on demand

            options = {
                'raw': args.input,
                'max_games': args.max_games,
            }
            overrides = {key: value for key, value in options.items() if value is not None}
            config = GamesConfig.model_validate(overrides)
            sys.stdout.write(f'{transform_games(config, args.out / "games")}\n')
        elif args.command == 'train':
            from lichessbot.train import train  # noqa: PLC0415 - only load MLflow for training

            # MLflow can print tracking URLs; keep stdout usable as the resume ID.
            with redirect_stdout(sys.stderr):
                run_id = train(args.config, args.resume)
            sys.stdout.write(f'{run_id}\n')
        elif args.command == 'export':
            from lichessbot.export import export_checkpoint  # noqa: PLC0415 - load on demand

            sys.stdout.write(f'{export_checkpoint(args.run, args.out)}\n')
        else:
            parser.print_help()
    except (OSError, ValueError, RuntimeError) as error:
        sys.stderr.write(f'lichessbot: {error}\n')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())  # pragma: no cover
