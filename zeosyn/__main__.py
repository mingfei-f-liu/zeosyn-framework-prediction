"""Command-line interface for the grouped ZeoSyn workflow."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Prepare data and features")
    prepare.add_argument("--source", type=Path)
    train = commands.add_parser("grouped-main", help="Train and score the grouped benchmark")
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--locked-run", type=Path, help="Refit the six locked finalists")
    train.add_argument("--threads", type=int, default=4)
    verify = commands.add_parser("verify-grouped-main", help="Verify saved grouped benchmark results")
    verify.add_argument("--run", type=Path)
    verify.add_argument("--replay", action="store_true", help="Replay the saved model probabilities")
    args = parser.parse_args()
    if args.command == "prepare":
        from zeosyn.dataset import prepare
        prepare(args.source)
    else:
        from zeosyn.modeling.grouped_fourfold import MAIN_RUN, run, verify
        if args.command == "grouped-main":
            run(args.out, args.threads, args.locked_run)
        else:
            verify(args.run or MAIN_RUN, replay_models=args.replay)


if __name__ == "__main__":
    main()
