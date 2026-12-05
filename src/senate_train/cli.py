"""Command-line entry point: `uv run senate-train <command> [options]`.

Once per machine:
    senate-train setup [--template perlmutter|greatlakes|dgx-spark|local]   write profile.yaml
    senate-train check                          is this machine ready?
    senate-train smoke-test                     tiny end-to-end run (expects PASS)
Experiments:
    senate-train datasets [NAME ...]            list datasets / baselines of one
    senate-train fetch DATASET ...              download data + model (login node)
    senate-train estimate DATASET ...           time a GPU and size jobs (inside salloc)
    senate-train run DATASET ... [--recipe R] [--seed N ...] [--set k=v --tag T] [--dry-run]
    senate-train status [RUN ...]               progress of runs on this machine
    senate-train resume RUN ...                 continue interrupted runs
    senate-train cancel RUN ...                 stop queued/running jobs (resumable)
    senate-train upload RUN ... | --all         (re)upload results to Hugging Face
Laptop:
    senate-train pull [PATTERN]                 download results + summary table
"""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    overview = __doc__.split("\n", 2)[2]
    p = argparse.ArgumentParser(prog="senate-train",
                                description="Train, validate, test and publish synth-senate "
                                "vote models.",
                                epilog=overview + "\nDetails: README.md. Every command has "
                                "--help.", formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", help="profile.yaml to use (default: repo root, or "
                   "$SENATE_TRAIN_PROFILE)")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    s = sub.add_parser("setup", help="write this machine's profile.yaml, then check it")
    s.add_argument("--template", help="perlmutter | greatlakes | dgx-spark | local")
    s.add_argument("--user", help="your name (recorded in runs)")
    s.add_argument("--account", help="Slurm account")
    s.add_argument("--workdir", help="folder for runs and checkpoints")
    s.add_argument("--hf-home", dest="hf_home", help="Hugging Face cache folder")
    s.add_argument("--yes", action="store_true", help="accept defaults without asking")
    s.add_argument("--force", action="store_true", help="overwrite an existing profile.yaml")
    s.add_argument("--recipe", default="lora", help=argparse.SUPPRESS)

    s = sub.add_parser("check", help="check profile, packages, Hugging Face access, Slurm, GPU")
    s.add_argument("--recipe", default="lora", help="check access to this recipe's model")

    s = sub.add_parser("smoke-test", help="toy data + a tiny model end to end (~10 min)")
    s.add_argument("--time", default="00:30:00", help="Slurm time limit (default 00:30:00)")

    s = sub.add_parser("datasets", help="list datasets on Hugging Face, or show the test "
                       "baselines of some")
    s.add_argument("names", nargs="*", metavar="NAME")
    s.add_argument("--yes", action="store_true", help="allow downloading a large test split")

    s = sub.add_parser("fetch", help="download datasets and the model; run integrity checks")
    s.add_argument("datasets", nargs="+", metavar="DATASET")
    s.add_argument("--recipe", default="lora")

    s = sub.add_parser("estimate", help="time this GPU and print hours / time limits "
                       "(run inside an interactive GPU allocation)")
    s.add_argument("datasets", nargs="+", metavar="DATASET")
    s.add_argument("--recipe", default="lora")
    s.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a setting")
    s.add_argument("--allow-cpu", action="store_true", help=argparse.SUPPRESS)

    s = sub.add_parser("run", help="train + validate + test + upload, one run per dataset "
                       "and seed")
    s.add_argument("datasets", nargs="+", metavar="DATASET",
                   help="dataset name in synth-senate/data (or a local folder)")
    s.add_argument("--recipe", default="lora", help="lora (default) | zeroshot | g1 | smoke | "
                   "path.yaml")
    s.add_argument("--seed", type=int, nargs="+", help="one or more seeds (default 0)")
    s.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="override a recipe setting, e.g. train.epochs=1 (needs --tag)")
    s.add_argument("--tag", help="name for a run with --set overrides")
    s.add_argument("--time", help="Slurm time limit (default: sized from `estimate`)")
    s.add_argument("--dry-run", action="store_true",
                   help="checks + one rendered prompt + sizes; create/submit nothing")
    s.add_argument("--force", action="store_true", help="start again even if the run exists")
    s.add_argument("--yes", action="store_true", help="allow a very large training set")

    for name, help_ in (("status", "progress of runs on this machine"),
                        ("resume", "continue interrupted or failed runs"),
                        ("cancel", "cancel queued/running jobs (resume later)"),
                        ("upload", "upload results to Hugging Face again")):
        s = sub.add_parser(name, help=help_)
        s.add_argument("runs", nargs="*" if name in ("status", "upload") else "+", metavar="RUN",
                       help="run IDs (or a prefix / pattern)")
        if name == "resume":
            s.add_argument("--time", help="Slurm time limit (default: sized automatically)")
        if name == "upload":
            s.add_argument("--all", action="store_true", help="every run not yet uploaded")

    s = sub.add_parser("pull", help="download results (no adapters) and print a summary")
    s.add_argument("pattern", nargs="?", default="*", help="run ID pattern, e.g. 'S1-*'")
    s.add_argument("--dest", default="results", help="local folder (default: results)")
    s.add_argument("--adapters", action="store_true", help="also download LoRA adapters")
    s.add_argument("--smoke", action="store_true", help="smoke-test runs instead (check setups)")

    sub.add_parser("_job").add_argument("run_dir")  # internal: one segment of a run (job.sh)
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    if args.profile:
        import os

        os.environ["SENATE_TRAIN_PROFILE"] = args.profile
    if args.command == "_job":
        from pathlib import Path

        from senate_train.pipeline import run_job

        return run_job(Path(args.run_dir))

    from senate_train import commands
    from senate_train.data import DataError
    from senate_train.profile import ProfileError
    from senate_train.recipes import RecipeError
    from senate_train.slurm import SlurmError

    handler = getattr(commands, "cmd_" + args.command.replace("-", "_"))
    try:
        return handler(args)
    except (commands.UserError, ProfileError, RecipeError, DataError, SlurmError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
