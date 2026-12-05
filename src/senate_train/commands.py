"""What each `senate-train` command does (cli.py only parses arguments)."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from senate_train import REPO_ROOT, __version__, hub, recipes, slurm
from senate_train.data import check_dataset, iter_split
from senate_train.files import atomic_write_text, now_iso, read_json, write_json
from senate_train.pipeline import select_examples
from senate_train.profile import Profile, load_profile, run_setup
from senate_train.rundir import Run
from senate_train.sizing import (estimate_run, format_time, hours, load_speeds, parse_time,
                                 speed_key, time_limit)

LARGE_TRAIN_TOKENS = 500e6  # above this per epoch, `run` asks for --yes


class UserError(Exception):
    """A problem the user can fix; printed without a traceback."""


# ---- shared helpers ---------------------------------------------------------------------

def load(args) -> Profile:
    profile = load_profile(getattr(args, "profile", None))
    profile.apply_env()
    return profile


def load_optional(args) -> Profile | None:
    """Laptop commands (datasets, pull) work without a profile."""
    from senate_train.profile import ProfileError

    try:
        return load(args)
    except ProfileError:
        return None


def git_info() -> dict:
    def git(*a: str) -> str:
        return subprocess.run(["git", "-C", str(REPO_ROOT), *a], capture_output=True,
                              text=True, timeout=20).stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD") or None,
                "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.TimeoutExpired):
        return {"commit": None, "dirty": None}


def fetch_dataset(profile: Profile, ref: str, revision: str | None = None,
                  local_only: bool = False) -> tuple[Path, str, dict]:
    """Download (or find) a dataset and run the integrity checks (cached per commit)."""
    try:
        folder, sha = hub.dataset_snapshot(ref, data_repo=profile.data_repo, revision=revision,
                                           local_only=local_only)
    except hub.HubError as e:
        raise UserError(str(e)) from None
    cache = profile.cache_dir / f"checked-{folder.name}-{sha}.json"
    if sha != "local" and cache.exists():
        return folder, sha, read_json(cache)
    report = check_dataset(folder)
    if sha != "local":
        write_json(cache, report)
    return folder, sha, report


def try_tokenizer(model_dir: Path):
    try:
        from senate_train.engine.model import load_tokenizer
    except ImportError:
        return None
    return load_tokenizer(model_dir)


def example_lengths(profile: Profile, tokenizer, recipe: dict, examples: list,
                    key: str) -> list[int]:
    """Prompt + longest-answer token counts, cached under workdir/cache/."""
    if not examples:
        return []
    from senate_train.engine.score import Encoder, make_plan

    plan = make_plan(tokenizer, recipe["choices"], recipe["prompt_format"])
    extra = max(len(t) for t in plan.token_ids)
    ids_hash = hashlib.sha1("\n".join(e.id for e in examples).encode()).hexdigest()[:12]
    path = profile.cache_dir / f"lengths-{key}-{ids_hash}.json"
    if path.exists():
        return read_json(path)
    enc = Encoder(tokenizer, recipe["prompt_format"])
    texts = [enc.text(e) for e in examples]
    lengths = []
    for i in range(0, len(texts), 256):
        batch = tokenizer(texts[i:i + 256], add_special_tokens=False)["input_ids"]
        lengths += [len(x) + 1 + extra for x in batch]  # + BOS + answer
    write_json(path, lengths)
    return lengths


def plan_lengths(profile: Profile, tokenizer, recipe: dict, chosen: dict, key: str) -> dict:
    return {"train": example_lengths(profile, tokenizer, recipe, chosen["train"], key + "-train"),
            "val": example_lengths(profile, tokenizer, recipe, chosen["val"], key + "-val"),
            "eval": [L for split, exs in chosen["eval"].items()
                     for L in example_lengths(profile, tokenizer, recipe, exs,
                                              f"{key}-eval-{split}")]}


def length_key(name: str, sha: str, recipe: dict, model_sha: str) -> str:
    blob = json.dumps([name, sha, recipe["model"], model_sha, recipe["prompt_format"],
                       recipe["choices"]])
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def size_job(profile: Profile, recipe: dict, lengths: dict | None,
             run: Run | None = None) -> tuple[int | None, int, str]:
    """(time limit in seconds, expected number of jobs, note)."""
    max_s = profile.max_time_seconds
    if profile.launcher != "slurm":
        return None, 1, ""
    tr = recipe.get("train")
    key = speed_key(profile.gpu_family or "?", recipe["model"],
                    tr["lora"]["r"] if tr else None, bool(tr and tr["gradient_checkpointing"]))
    speed = load_speeds(profile.workdir / "throughput.json").get(key)
    if speed is None or lengths is None:
        fallback = max_s or 4 * 3600
        return fallback, 0, ("no measured speed for this GPU + model yet, so the job asks for "
                             f"{format_time(fallback)}; run `senate-train estimate` once to size "
                             "jobs")
    est = estimate_run(speed, train_lengths=lengths["train"], val_lengths=lengths["val"],
                       eval_lengths=lengths["eval"], epochs=tr["epochs"] if tr else 1,
                       evals_per_epoch=tr["evals_per_epoch"] if tr else 0,
                       eval_at_start=bool(tr and tr["eval_at_start"]), training=tr is not None)
    train_s, evals_s, final_s = est.train_s, est.val_evals_s, est.final_eval_s
    if run is not None:  # resuming: only what is left
        t = run.stage("train")
        if run.done("train"):
            train_s = evals_s = 0.0
        elif t.get("total_steps"):
            left = 1 - t.get("global_step", 0) / t["total_steps"]
            train_s, evals_s = train_s * left, evals_s * left
        e = run.stage("evaluate")
        if run.done("evaluate"):
            final_s = 0.0
        elif e.get("chunks_total"):
            final_s *= 1 - e.get("chunks_done", 0) / e["chunks_total"]
    total = train_s + evals_s + final_s + est.load_s
    limit, segments = time_limit(total, max_s, est.load_s)
    return limit, segments, f"estimated {hours(total)} h on {profile.gpu_family}"


def find_runs(profile: Profile, names: list[str] | None) -> list[Run]:
    runs_dir = profile.runs_dir
    all_dirs = sorted((d for d in runs_dir.iterdir() if (d / "run.yaml").exists()),
                      key=lambda d: d.stat().st_mtime) if runs_dir.exists() else []
    if not names:
        return [Run.load(d) for d in all_dirs]
    picked = []
    for name in names:
        hits = [d for d in all_dirs if d.name == name] or \
            [d for d in all_dirs if fnmatch.fnmatch(d.name, name) or d.name.startswith(name)]
        if not hits:
            raise UserError(f"no run matches {name!r} in {runs_dir} (see `senate-train status`)")
        picked += [d for d in hits if d not in picked]
    return [Run.load(d) for d in picked]


def job_state(profile: Profile, run: Run) -> str | None:
    if profile.launcher != "slurm" or not run.last_job:
        return None
    return slurm.job_state(run.last_job["id"])


# ---- setup / check ----------------------------------------------------------------------

def cmd_setup(args) -> int:
    answers = {"user": args.user, "account": args.account, "workdir": args.workdir,
               "hf_home": args.hf_home}
    path = run_setup(args.template, answers, path=getattr(args, "profile", None), yes=args.yes,
                     force=args.force)
    print(f"wrote {path}\n")
    return cmd_check(args)


def cmd_check(args) -> int:
    from senate_train.checks import run_all

    profile = load(args)
    model = recipes.resolve(args.recipe)["model"] if getattr(args, "recipe", None) else \
        recipes.DEFAULTS["model"]
    results = run_all(profile, model)
    for c in results:
        print(c.line())
    failed = [c for c in results if c.level == "fail"]
    print(f"\n{'all good' if not failed else f'{len(failed)} problem(s) to fix'}")
    return 1 if failed else 0


# ---- datasets / fetch / estimate ---------------------------------------------------------

def cmd_datasets(args) -> int:
    import pandas as pd

    from senate_train import DATA_REPO
    from senate_train.metrics import dataset_baselines, format_table

    profile = load_optional(args)
    data_repo = profile.data_repo if profile else DATA_REPO
    if not args.names:
        rows = []
        for name in hub.list_datasets(data_repo):
            meta = hub.dataset_meta(name, data_repo=data_repo)
            c = meta.get("counts", {})
            chars = (meta.get("prompt_chars") or {}).get("median")
            rows.append({"dataset": name, "train": (c.get("train") or {}).get("examples"),
                         "val": (c.get("val") or {}).get("examples"),
                         "test": (c.get("test") or {}).get("examples"),
                         "senators": len(meta.get("per_senator", {})) or None,
                         "median_tokens~": int(chars / 4) if chars else None})
        print(format_table(pd.DataFrame(rows)))
        print("\nDetails and baselines for one dataset: senate-train datasets NAME")
        return 0
    for name in args.names:
        meta = hub.dataset_meta(name, data_repo=data_repo)
        counts = meta.get("counts") or {}
        n_test = (counts.get("test") or {}).get("examples") or 0
        if n_test > 20000 and not args.yes:
            raise UserError(f"{name} has {n_test} test examples (a large download); add --yes")
        test_file = hub.dataset_file(name, "test.jsonl", data_repo=data_repo)
        rows = [{"bioguide_id": e.senator, "gold": e.label,
                 "caucus_majority": e.meta.get("caucus_majority")}
                for e in iter_split(test_file.parent, "test")]
        sizes = ", ".join(f"{s} {(counts.get(s) or {}).get('examples')}" for s in
                          ("train", "val", "test") if counts.get(s))
        print(f"\n{name}: {sizes}" + (f"; built {meta['created_at'][:10]}"
                                      if meta.get("created_at") else ""))
        print("Test-split baselines (the bar a model must clear):")
        print(format_table(dataset_baselines(rows)))
    return 0


def cmd_fetch(args) -> int:
    profile = load(args)
    recipe = recipes.resolve(args.recipe)
    problem = hub.access_problem(recipe["model"])
    if problem:
        raise UserError(problem)
    model_dir, model_sha = hub.model_snapshot(recipe["model"], revision=recipe["model_revision"])
    print(f"model {recipe['model']} @ {model_sha[:10]} -> {model_dir}")
    tok = try_tokenizer(model_dir)
    for ref in args.datasets:
        folder, sha, report = fetch_dataset(profile, ref)
        line = f"dataset {ref} @ {sha[:10]}: " + ", ".join(
            f"{s} {v['n']}" for s, v in report["splits"].items()) + " (checks passed)"
        if tok is not None:
            chosen = select_examples(recipe, folder, 0)
            lengths = plan_lengths(profile, tok, recipe, chosen,
                                   length_key(folder.name, sha, recipe, model_sha))
            every = lengths["train"] + lengths["val"] + lengths["eval"]
            too_long = sum(L > recipe["max_prompt_tokens"] for L in every)
            line += (f"; tokens max {max(every)}, train {sum(lengths['train']) / 1e6:.1f}M "
                     f"per epoch" + (f"; {too_long} prompts over max_prompt_tokens!"
                                     if too_long else ""))
        print(line)
    return 0


def cmd_estimate(args) -> int:
    import numpy as np

    from senate_train.metrics import format_table
    from senate_train.sizing import Fit, Speed, charge, gpu_family_of, save_speed

    profile = load(args)
    recipe = recipes.resolve(args.recipe, args.set or [])
    try:
        import torch
    except ImportError:
        raise UserError("estimate needs the training stack (run it on the GPU machine)") from None
    if not torch.cuda.is_available() and not args.allow_cpu:
        print("No GPU here. Run estimate inside a short interactive GPU allocation, e.g.:")
        print(f"  salloc {profile.interactive or '<your interactive GPU options>'}")
        print(f"  uv run senate-train estimate {' '.join(args.datasets)}\n  exit")
        return 2
    from senate_train.engine.bench import benchmark
    from senate_train.engine.model import load_tokenizer

    try:
        model_dir, model_sha = hub.model_snapshot(recipe["model"],
                                                  revision=recipe["model_revision"],
                                                  local_only=True)
    except Exception:
        model_dir, model_sha = hub.model_snapshot(recipe["model"],
                                                  revision=recipe["model_revision"])
    tok = load_tokenizer(model_dir)
    plans = {}
    for ref in args.datasets:
        try:
            folder, sha, _ = fetch_dataset(profile, ref, local_only=True)
        except Exception:
            folder, sha, _ = fetch_dataset(profile, ref)
        chosen = select_examples(recipe, folder, 0)
        lengths = plan_lengths(profile, tok, recipe, chosen,
                               length_key(folder.name, sha, recipe, model_sha))
        plans[ref] = (chosen, lengths)
    first_chosen, first_lengths = plans[args.datasets[0]]
    pool = first_chosen["train"] or [e for exs in first_chosen["eval"].values() for e in exs]
    pool_len = np.array(first_lengths["train"] or first_lengths["eval"])
    longest = max(max(lg["train"] + lg["val"] + lg["eval"]) for _, lg in plans.values())
    picks = sorted({int(np.argmin(np.abs(pool_len - np.percentile(pool_len, q))))
                    for q in (10, 50, 90, 100)})
    print(f"benchmarking {recipe['model']} on {len(picks)} examples "
          f"({', '.join(str(pool_len[i]) for i in picks)} tokens)...")
    b = benchmark(model_dir=model_dir, recipe=recipe, tokenizer=tok,
                  examples=[pool[i] for i in picks])
    tr = recipe.get("train")
    fam = gpu_family_of(b["gpu"], profile.gpu_family)
    speed = Speed(key=speed_key(fam, recipe["model"], tr["lora"]["r"] if tr else None,
                                bool(tr and tr["gradient_checkpointing"])),
                  gpu=b["gpu"], model=recipe["model"], train=b["train_fit"] or Fit(0, 0, 0),
                  forward=b["forward_fit"], load_seconds=b["load_s"],
                  peak_memory_gb=b["peak_memory_gb"], total_memory_gb=b["total_memory_gb"],
                  measured_at=now_iso())
    save_speed(profile.workdir / "throughput.json", speed)
    if b["peak_memory_gb"] and b["total_memory_gb"]:
        print(f"peak GPU memory {b['peak_memory_gb']} of {b['total_memory_gb']} GB "
              f"(at {b['max_tokens']} tokens)")
        if b["peak_memory_gb"] > 0.92 * b["total_memory_gb"]:
            print("WARNING: close to the GPU's memory; long prompts may run out of memory")
    if longest > b["max_tokens"] * 1.05:
        print(f"note: the longest prompt across these datasets has {longest} tokens; the "
              f"benchmark's longest had {b['max_tokens']}")
    import pandas as pd

    rows, worst = [], None
    for ref, (_, lg) in plans.items():
        est = estimate_run(speed, train_lengths=lg["train"], val_lengths=lg["val"],
                           eval_lengths=lg["eval"], epochs=tr["epochs"] if tr else 1,
                           evals_per_epoch=tr["evals_per_epoch"] if tr else 0,
                           eval_at_start=bool(tr and tr["eval_at_start"]),
                           training=tr is not None)
        limit, segs = time_limit(est.total_s, profile.max_time_seconds, est.load_s)
        cost = charge(est.total_s, profile.gpus, profile.charge_per_gpu_hour)
        rows.append({"dataset": ref, "train_h": hours(est.train_s),
                     "validation_h": hours(est.val_evals_s), "test_h": hours(est.final_eval_s),
                     "total_h": hours(est.total_s), profile.charge_unit: f"{cost:.2f}",
                     "time_limit": format_time(limit), "jobs": segs})
        if worst is None or est.total_s > worst[1].total_s:
            worst = (ref, est, limit, segs)
    print("\n" + format_table(pd.DataFrame(rows)))
    total = sum(float(r["total_h"]) for r in rows)
    print(f"\nall runs: {total:.1f} GPU-hours = "
          f"{total * profile.gpus * profile.charge_per_gpu_hour:.2f} {profile.charge_unit}")
    if tr:
        print(f"(upper bound: {tr['epochs']} epochs; early stopping usually ends sooner)")
    ref, est, limit, segs = worst
    print(f"longest: {ref}, {hours(est.total_s)} h -> time limit {format_time(limit)}"
          + (f", {segs} jobs in a row (they continue automatically)" if segs > 1 else ""))
    print("\nSubmit (each job's time limit is sized automatically from this measurement):")
    recipe_flag = "" if args.recipe == "lora" else f" --recipe {args.recipe}"
    print(f"  uv run senate-train run {' '.join(args.datasets)}{recipe_flag}")
    if profile.launcher == "slurm":
        print("Equivalent sbatch line for the longest run:")
        print(f"  sbatch --time={format_time(limit)} " + " ".join(
            f"--{k}={v}" if v is not True else f"--{k}" for k, v in profile.sbatch.items()
            if v not in (None, False)) + " <job.sh>")
    print(f"\nsaved this GPU's speed to {profile.workdir / 'throughput.json'}")
    return 0


# ---- run / status / resume / cancel / upload ---------------------------------------------

def prepare_run(profile: Profile, ref: str, recipe_name: str, recipe: dict, seed: int | None,
                tag: str | None, *, force: bool = False, dry_run: bool = False,
                yes: bool = False,
                upload_path: str | None = None) -> tuple[Run | None, dict | None]:
    """Create (or reuse) the run folder after all pre-flight checks. Returns (run, lengths)."""
    local = hub.is_local(ref)
    name = Path(ref).name if local else ref
    rid = recipes.run_id(name, recipe_name, seed, tag)
    chash = recipes.config_hash(name, recipe_name, recipe, seed)
    run_dir = profile.runs_dir / rid
    upload_path = upload_path or f"runs/{rid}"
    if (run_dir / "run.yaml").exists() and not dry_run:
        run = Run.load(run_dir)
        if run.config.get("config_hash") != chash:
            raise UserError(f"{rid} already exists with different settings; use --tag NAME for "
                            f"a new run (or delete {run_dir})")
        if slurm.is_active(job_state(profile, run)):
            raise UserError(f"{rid} is already queued or running (job {run.last_job['id']}); "
                            f"see `senate-train status {rid}`")
        if run.state["status"] == "done" and not force:
            raise UserError(f"{rid} is already done (see `senate-train status {rid}`); use "
                            "--force to run it again from scratch")
        if not force:
            print(f"{rid}: continuing the existing run")
            return run, None
        shutil.rmtree(run_dir)
    if not local and not force and not dry_run and \
            hub.run_exists(profile.results_repo, upload_path):
        raise UserError(f"{upload_path} already exists in {profile.results_repo} (another "
                        "machine?); use --tag NAME, or --force to replace it")
    problem = hub.access_problem(recipe["model"])
    if problem:
        raise UserError(problem)
    folder, ds_sha, report = fetch_dataset(profile, ref)
    # a dry run needs only the tokenizer; a real run downloads the weights now (login node)
    model_dir, model_sha = hub.model_snapshot(recipe["model"], revision=recipe["model_revision"],
                                              weights=not dry_run)
    tok = try_tokenizer(model_dir)
    chosen = select_examples(recipe, folder, seed or 0)
    lengths = None
    summary = (f"{rid}: train {len(chosen['train'])}, validation sample {len(chosen['val'])}; "
               "final evaluation " + ", ".join(f"{s} {len(v)}" for s, v in chosen["eval"].items()))
    if tok is not None:
        lengths = plan_lengths(profile, tok, recipe, chosen,
                               length_key(folder.name, ds_sha, recipe, model_sha))
        every = lengths["train"] + lengths["val"] + lengths["eval"]
        too_long = sum(L > recipe["max_prompt_tokens"] for L in every)
        if too_long:
            raise UserError(f"{name}: {too_long} prompts are longer than max_prompt_tokens "
                            f"({recipe['max_prompt_tokens']}; longest {max(every)}). Nothing is "
                            "cut silently: raise it (--set max_prompt_tokens=N --tag T) or "
                            "rebuild the dataset with smaller limits.")
        train_tokens = sum(lengths["train"])
        summary += (f"; prompts up to {max(every)} tokens, {train_tokens / 1e6:.1f}M training "
                    "tokens per epoch")
        if train_tokens > LARGE_TRAIN_TOKENS and not yes:
            raise UserError(f"{name}: {train_tokens / 1e6:.0f}M training tokens per epoch is "
                            "very large. Rebuild with make-dataset --max-train-per-senator, or "
                            "add --yes if you mean it.")
    print(summary)
    if dry_run:
        from senate_train.engine.score import Encoder, make_plan

        sample = (chosen["train"] or [e for v in chosen["eval"].values() for e in v])[0]
        text = Encoder(tok, recipe["prompt_format"]).text(sample) if tok else "(no tokenizer)"
        print(f"\n--- example prompt ({sample.id}, label {sample.label}) ---\n"
              f"{text[:700]}\n[...]\n{text[-500:]}\n---")
        if tok is not None:
            print("choices: " + make_plan(tok, recipe["choices"],
                                          recipe["prompt_format"]).describe(tok))
        limit, segs, note = size_job(profile, recipe, lengths)
        if limit:
            jobs = f" ({segs} jobs in a row)" if segs > 1 else ""
            print(f"job time limit: {format_time(limit)}{jobs}" + (f"; {note}" if note else ""))
        return None, lengths
    config = {
        "run_id": rid, "config_hash": chash,
        "dataset": {"name": name, "ref": str(Path(ref).resolve()) if local else ref,
                    "local": local, "revision": ds_sha, "checks": report},
        "recipe_name": Path(recipe_name).stem, "recipe": recipe, "seed": seed,
        "model": {"name": recipe["model"], "revision": model_sha},
        "upload_path": upload_path, "created_at": now_iso(),
        "created_by": {"user": profile.user, "machine": profile.machine},
        "code": git_info(), "senate_train_version": __version__,
    }
    return Run.create(run_dir, config), lengths


def launch(profile: Profile, run: Run, lengths: dict | None = None,
           time_override: str | None = None) -> int:
    if profile.launcher == "local":
        from senate_train.pipeline import run_job

        print(f"running {run.id} in this terminal (use tmux on a shared machine; Ctrl-C saves "
              "and stops; `senate-train resume` continues)")
        return run_job(run.dir, profile)
    if lengths is None:
        tok = None
        try:
            model_dir, _ = hub.model_snapshot(run.config["model"]["name"],
                                              revision=run.config["model"]["revision"],
                                              local_only=True)
            tok = try_tokenizer(model_dir)
        except Exception:
            pass
        if tok is not None:
            ds = run.config["dataset"]
            folder, sha, _ = fetch_dataset(profile, ds["ref"],
                                           revision=None if ds["local"] else ds["revision"],
                                           local_only=True)
            lengths = plan_lengths(profile, tok, run.recipe,
                                   select_examples(run.recipe, folder, run.seed),
                                   length_key(folder.name, sha, run.recipe,
                                              run.config["model"]["revision"]))
    limit, segs, note = size_job(profile, run.recipe, lengths, run)
    if time_override:
        limit = parse_time(time_override)
    script = slurm.render_job_script(run_id=run.id, run_dir=run.dir, profile=profile,
                                     time_limit_s=limit, python=sys.executable,
                                     profile_path=profile.path)
    run.logs_dir.mkdir(parents=True, exist_ok=True)  # Slurm does not create --output folders
    atomic_write_text(run.path("job.sh"), script)
    job = slurm.submit(run.path("job.sh"))
    run.state["jobs"].append({"id": job, "submitted_at": now_iso(),
                              "time_limit": format_time(limit)})
    run.state["status"] = "submitted"
    run.save()
    print(f"{run.id}: submitted job {job}, time limit {format_time(limit)}"
          + (f", about {segs} jobs in a row" if segs > 1 else "") + (f" ({note})" if note else ""))
    return 0


def cmd_run(args) -> int:
    profile = load(args)
    if args.set and not args.tag:
        raise UserError("--set changes the experiment, so name it with --tag NAME (the run ID "
                        "must say how it differs)")
    recipe = recipes.resolve(args.recipe, args.set or [])
    seeds = args.seed or [0]
    if recipe["train"] is None:
        seeds = [None]
    prepared = []
    for ref in args.datasets:
        for seed in seeds:
            prepared.append(prepare_run(profile, ref, args.recipe, recipe, seed, args.tag,
                                        force=args.force, dry_run=args.dry_run, yes=args.yes))
    if args.dry_run:
        print("\n(dry run: nothing created or submitted)")
        return 0
    code = 0
    for run, lengths in prepared:
        code = max(code, launch(profile, run, lengths, args.time))
    if profile.launcher == "slurm":
        print("\nCheck progress with: senate-train status")
    return code


def _fmt_eta(seconds) -> str:
    if not seconds:
        return "-"
    return f"{seconds / 3600:.1f}h" if seconds >= 3600 else f"{seconds / 60:.0f}m"


def _test_metric(run: Run, key: str = "accuracy"):
    p = run.path("metrics.json")
    if not p.exists():
        return None
    return ((read_json(p).get("splits") or {}).get("test") or {}).get(key)


def cmd_status(args) -> int:
    import pandas as pd

    from senate_train.metrics import format_table

    profile = load(args)
    runs = find_runs(profile, args.runs)
    if not runs:
        print(f"no runs yet in {profile.runs_dir}")
        return 0
    if args.runs and len(runs) == 1:
        return _status_detail(profile, runs[0])
    rows = []
    for run in runs:
        state = run.state["status"]
        js = job_state(profile, run) if state in ("submitted", "running", "interrupted") else None
        if js:
            state = f"{state} ({js.split()[0].lower()})"
        t, e = run.stage("train"), run.stage("evaluate")
        train = t["status"] if t["status"] in ("done", "skipped", "pending") else \
            f"{t.get('global_step', 0)}/{t.get('total_steps', '?')}"
        ev = e["status"] if e["status"] in ("done", "pending") else \
            f"{e.get('chunks_done', 0)}/{e.get('chunks_total', '?')}"
        best = (t.get("best") or {}).get("nll")
        rows.append({"run": run.id, "status": state, "train": train,
                     "best_val_nll": best, "eta": _fmt_eta(t.get("eta_s"))
                     if t["status"] == "running" else "-", "evaluate": ev,
                     "test_acc": _test_metric(run), "upload": run.stage("upload")["status"]})
    print(format_table(pd.DataFrame(rows)))
    if any(r["upload"] == "failed" for r in rows):
        print("\nSome uploads failed: senate-train upload --all")
    return 0


def _f4(x) -> str:
    return "-" if x is None else f"{x:.4f}"


def _status_detail(profile: Profile, run: Run) -> int:
    print(f"run      {run.id}\nfolder   {run.dir}\nstatus   {run.state['status']}"
          + (f" ({run.state.get('interrupted_reason')})"
             if run.state["status"] == "interrupted" else ""))
    if run.state.get("error"):
        print(f"error    {run.state['error']}")
    if run.last_job:
        print(f"job      {run.last_job['id']} ({job_state(profile, run) or 'unknown'}), "
              f"{len(run.state['jobs'])} job(s), {run.state['segments']} segment(s)")
    for name in ("train", "evaluate", "upload"):
        s = {k: v for k, v in run.stage(name).items() if k not in ("best",)}
        print(f"{name:<9}{json.dumps(s, default=str)}")
    best = run.stage("train").get("best")
    if best:
        print(f"best val step {best.get('step')}: nll {_f4(best.get('nll'))}, accuracy "
              f"{_f4(best.get('accuracy'))}, balanced {_f4(best.get('balanced_accuracy'))}")
    mpath = run.path("metrics.json")
    if mpath.exists():
        m = read_json(mpath)["splits"].get("test") or {}
        base = m.get("baselines") or {}
        brk = m.get("breaks") or {}
        print(f"test     accuracy {_f4(m.get('accuracy'))}, balanced "
              f"{_f4(m.get('balanced_accuracy'))}, nll {_f4(m.get('nll'))} | B1 always-Yea "
              f"{_f4(base.get('always_yea'))}, B2 caucus {_f4(base.get('caucus_majority'))} | "
              f"breaks n={brk.get('n')} accuracy {_f4(brk.get('accuracy_on_breaks'))}")
        if run.config.get("recipe_name") == "smoke":
            ok = (m.get("accuracy") or 0) >= 0.95
            print(f"smoke test: {'PASS' if ok else 'FAIL'} (test accuracy >= 0.95 expected)")
    log = run.logs_dir / "job.log"
    if log.exists():
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
        print(f"\nlast lines of {log}:\n" + "\n".join(lines))
    return 0


def cmd_resume(args) -> int:
    profile = load(args)
    code = 0
    for run in find_runs(profile, args.runs):
        if slurm.is_active(job_state(profile, run)):
            print(f"{run.id}: already queued or running (job {run.last_job['id']})")
            continue
        if run.state["status"] == "done":
            if run.done("upload"):
                print(f"{run.id}: already done")
            else:
                from senate_train.pipeline import upload

                print(f"{run.id}: only the upload is missing; uploading")
                upload(run, profile, final=True)
            continue
        run.continue_marker.unlink(missing_ok=True)
        code = max(code, launch(profile, run, None, args.time))
    return code


def cmd_cancel(args) -> int:
    profile = load(args)
    for run in find_runs(profile, args.runs):
        js = job_state(profile, run)
        if slurm.is_active(js):
            slurm.cancel(run.last_job["id"])
            run.state["status"] = "cancelled"
            run.save()
            print(f"{run.id}: cancelled job {run.last_job['id']} (resume later with "
                  f"`senate-train resume {run.id}`)")
        else:
            print(f"{run.id}: no active job")
    return 0


def cmd_upload(args) -> int:
    from senate_train.pipeline import upload

    profile = load(args)
    runs = find_runs(profile, None if args.all else args.runs)
    if not runs:
        raise UserError("name the runs to upload, or use --all")
    code = 0
    for run in runs:
        if args.all and run.done("upload"):
            continue
        if run.done("evaluate"):
            ok = upload(run, profile, final=True)
        elif run.done("train") and run.training:
            ok = upload(run, profile, final=False)
        else:
            print(f"{run.id}: nothing to upload yet")
            continue
        code = code if ok else 1
    return code


# ---- laptop -----------------------------------------------------------------------------

def cmd_pull(args) -> int:
    from senate_train.metrics import format_table, summary_row, summary_table

    from senate_train import RESULTS_REPO

    profile = load_optional(args)
    results_repo = profile.results_repo if profile else RESULTS_REPO
    dest = Path(args.dest)
    folder = "smoke" if args.smoke else "runs"
    hub.pull(results_repo=results_repo, pattern=args.pattern, dest=dest, adapters=args.adapters,
             folder=folder)
    rows = []
    for mpath in sorted(dest.glob(f"{folder}/*/metrics.json")):
        if fnmatch.fnmatch(mpath.parent.name, args.pattern):
            rows.append(summary_row(mpath.parent.name, read_json(mpath)))
    table = summary_table(rows)
    print(format_table(table))
    if rows:
        out = dest / ("smoke-summary.csv" if args.smoke else "summary.csv")
        table.to_csv(out, index=False)
        print(f"\n{len(rows)} run(s) in {dest / folder}; table saved to {out}")
    else:
        print(f"no finished runs matching {args.pattern!r} in {results_repo}/{folder}")
    return 0


def cmd_smoke_test(args) -> int:
    from senate_train.toy import write_toy

    profile = load(args)
    folder = write_toy(profile.workdir / "data" / "toy_easy")
    recipe = recipes.resolve("smoke")
    run, lengths = prepare_run(profile, str(folder), "smoke", recipe, 0, None, force=True,
                               upload_path=f"smoke/{profile.user}-{profile.machine}")
    code = launch(profile, run, lengths, time_override=args.time)
    if profile.launcher == "slurm":
        print(f"\nWhen the job ends: senate-train status {run.id}   (shows PASS/FAIL)")
        return code
    run = Run.load(run.dir)
    acc = _test_metric(run)
    ok = acc is not None and acc >= 0.95
    print(f"\nsmoke test {'PASS' if ok else 'FAIL'}: test accuracy {acc} (>= 0.95 expected)")
    return 0 if ok else 1
