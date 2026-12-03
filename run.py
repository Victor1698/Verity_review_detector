"""Prepare, train and evaluate VERITY review classifiers."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

from src.data import prepare
from src.experiments import run_benchmark
from src.external import run_external


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare-data", "train", "evaluate", "evaluate-external", "all"])
    parser.add_argument("--data", type=Path, default=Path("data/raw/fake reviews dataset.csv"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--external", type=Path, help="Raw generated CSV with publisher src_idx")
    parser.add_argument("--external-source", type=Path, help="Publisher source CSV matching src_idx")
    parser.add_argument("--smoke", action="store_true", help="Use separate folders and a stratified sample")
    parser.add_argument("--core-only", action="store_true", help="Skip extended robustness and enhanced models")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.smoke:
        args.out /= "smoke"
        args.artifacts /= "smoke"
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare-data":
        data = prepare(args.data, args.out)
        data.to_csv(args.out / "cleaned_reviews.csv", index=False)
    elif args.command == "evaluate":
        from src.reporting import reports
        reports(args.out)
    elif args.command == "evaluate-external":
        run_external(args)
    else:
        args.artifacts.mkdir(parents=True, exist_ok=True)
        run_benchmark(args)
        if args.command == "all":
            if args.external is not None:
                run_external(args)
            from src.reporting import reports
            reports(args.out)


if __name__ == "__main__":
    main()

