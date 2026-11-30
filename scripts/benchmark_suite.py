"""All of VisA and MVTec AD, every candidate, one process per run, resumable.

    python scripts/benchmark_suite.py --visa ~/datasets/visa --mvtec ~/datasets/mvtec_ad --out reports/benchmarks

Each (category, candidate) runs in its own process with GPU memory capped, so a crash or an
out-of-memory loses one run, and finished runs are never repeated. Models are trained on 80%
of the good training images. The other 20%, with pseudo-defects added, choose the model for a
category, so the test images are only ever measured. Six VisA categories are the development
set: ideas are tried there first. The other six and all of MVTec AD are held out.

The figure that matters on a line is the catch rate at the calibrated threshold: the share of
defective parts rejected when the threshold is set from good parts alone for 1% false rejects.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VISA = ["pcb1", "capsules", "macaroni2", "fryum", "candle", "pcb3",          # development
        "cashew", "chewinggum", "macaroni1", "pcb2", "pcb4", "pipe_fryum"]   # held out
DEV = {f"visa/{c}" for c in VISA[:6]}
MVTEC = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw",
         "tile", "toothbrush", "transistor", "wood", "zipper"]
# Official image counts (Bergmann et al., CVPR 2019): a download that differs is not MVTec AD.
MVTEC_COUNTS = {"bottle": (209, 83), "cable": (224, 150), "capsule": (219, 132), "carpet": (280, 117),
                "grid": (264, 78), "hazelnut": (391, 110), "leather": (245, 124), "metal_nut": (220, 115),
                "pill": (267, 167), "screw": (320, 160), "tile": (230, 117), "toothbrush": (60, 42),
                "transistor": (213, 100), "wood": (247, 79), "zipper": (240, 151)}


def check_mvtec(root: Path) -> list[str]:
    wrong = []
    for name, (train, test) in MVTEC_COUNTS.items():
        found = (len(list((root / name / "train" / "good").glob("*.png"))),
                 len(list((root / name / "test").glob("*/*.png"))))
        if found != (train, test):
            wrong.append(f"{name}: {found}, expected {(train, test)}")
    return wrong


def run(job: dict, out: Path, args) -> dict:
    target = out / f"{job['dataset'].replace('/', '__')}__{job['candidate']}.json"
    if target.exists():
        return json.loads(target.read_text())
    # A variant is written candidate+option, e.g. patchcore_dinov2_s+tiles2x2 or patchcore_dinov2_s+register.
    base, *options = job["candidate"].split("+")
    extra = [a for o in options for a in (["--tiles", o[5:]] if o.startswith("tiles") else ["--register"] if o == "register"
                                         else ["--max-train", o[5:]] if o.startswith("train")
                                         else ["--calibrate-on", "leave_one_out"] if o == "loo" else [])]
    command = [sys.executable, "-m", "src.inference.anomaly.benchmark", "--candidates", base, *extra,
               *(["--max-train", str(job["shots"])] if job.get("shots") else ["--validation"]), "--memory-fraction", str(args.memory_fraction), "--out", str(target.with_suffix(".tmp.json")),
               "--dinomaly-iters", str(args.dinomaly_iters), *job["source"]]
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1"}
    log = out / "logs" / (target.stem + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with open(log, "w") as fh:
        code = subprocess.run(command, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    tmp = target.with_suffix(".tmp.json")
    if code != 0 or not tmp.exists():
        return {"dataset": job["dataset"], "candidate": job["candidate"], "failed": f"exit {code}, see {log.name}",
                "seconds": round(time.time() - started)}
    result = json.loads(tmp.read_text())["results"][0]
    result["dataset"], result["shots"], result["candidate"] = job["dataset"], job.get("shots"), job["candidate"]
    target.write_text(json.dumps(result, indent=1, default=str))
    tmp.unlink()
    tmp.with_suffix(".md").unlink(missing_ok=True)
    return result


def saved(out: Path, results: list[dict]) -> list[dict]:
    """Every finished run in the folder, from this call or earlier ones, and this call's failures."""
    done = [json.loads(p.read_text()) for p in sorted(out.glob("*.json")) if not p.name.endswith(".tmp.json")]
    return done + [r for r in results if r.get("failed")]


def summarise(results: list[dict]) -> str:
    studies = [r for r in results if r.get("shots") and not r.get("failed")]
    results = [r for r in results if not r.get("shots") or r.get("failed")]
    by_dataset: dict[str, dict[str, dict]] = {}
    for r in results:
        if not r.get("failed"):
            by_dataset.setdefault(r["dataset"], {})[r["candidate"]] = r
    candidates = sorted({r["candidate"] for r in results})
    lines = ["| category | set | " + " | ".join(candidates) + " | chosen on validation | its catch rate | its false rejects |",
             "|---|---|" + "---|" * (len(candidates) + 3)]
    picked: dict[str, list[float]] = {"development": [], "held out": []}
    for dataset in sorted(by_dataset, key=lambda d: (d not in DEV, d)):
        runs = by_dataset[dataset]
        cells = [f"{runs[c]['calibrated_recall']:.2f} ({runs[c]['calibrated_frr']:.1%})" if c in runs else "–"
                 for c in candidates]
        if any(r.get("shots") for r in runs.values()):
            best = next(iter(runs.values()))      # a study of one model: nothing to choose
        else:
            best = min(runs.values(), key=lambda r: (-r.get("val_calibrated_recall", 0.0),
                                                     r.get("val_frr_at_recall_99", 1.0)))
        group = "development" if dataset.split("@")[0] in DEV else "held out"
        picked[group].append(best["calibrated_recall"])
        lines.append(f"| {dataset} | {group} | " + " | ".join(cells) +
                     f" | {best['candidate']} | {best['calibrated_recall']:.2f} | {best['calibrated_frr']:.3f} |")
    lines.append("")
    for group, values in picked.items():
        if values:
            lines.append(f"**{group}:** mean catch rate of the model chosen on validation {np.mean(values):.2f} "
                         f"(range {min(values):.2f} to {max(values):.2f}, {len(values)} categories)")
    failed = [f"{r['dataset']} {r['candidate']}: {r['failed']}" for r in results if r.get("failed")]
    if failed:
        lines += ["", "**Runs that did not finish:** " + "; ".join(failed)]
    if studies:
        sizes = sorted({r["shots"] for r in studies})
        names = sorted({(r["dataset"].split("@")[0], r["candidate"]) for r in studies})
        lines += ["", "**Fewer good parts:** catch rate (false rejects) when trained on only this many good images",
                  "", "| category | model | " + " | ".join(str(n) for n in sizes) + " |",
                  "|---|---|" + "---|" * len(sizes)]
        cell = {(r["dataset"].split("@")[0], r["candidate"], r["shots"]): r for r in studies}
        for dataset, candidate in names:
            row = [cell.get((dataset, candidate, n)) for n in sizes]
            lines.append(f"| {dataset} | {candidate} | " + " | ".join(
                f"{r['calibrated_recall']:.2f} ({r['calibrated_frr']:.1%})" if r else "–" for r in row) + " |")
    lines += ["", "Cells: catch rate at the calibrated threshold, with the share of good test parts rejected in "
              "brackets (target 1%, threshold set on good parts only)."]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--visa", type=Path)
    parser.add_argument("--mvtec", type=Path)
    parser.add_argument("--candidates", default="patchcore_wrn50,patchcore_dinov2_s,dinomaly_dinov2reg_b")
    parser.add_argument("--only", default="", help="Comma-separated datasets, e.g. visa/pcb1,mvtec/bottle")
    parser.add_argument("--dev-only", action="store_true")
    parser.add_argument("--shots", default="", help="Few-good-parts study: train on these many good images, e.g. 10,25,50")
    parser.add_argument("--dinomaly-iters", type=int, default=3000)
    parser.add_argument("--memory-fraction", type=float, default=0.8)
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "benchmarks")
    args = parser.parse_args()
    jobs = []
    for c in VISA if args.visa else []:
        jobs.append({"dataset": f"visa/{c}", "source": ["--visa", str(args.visa), "--categories", c]})
    if args.mvtec:
        wrong = check_mvtec(args.mvtec)
        if wrong:
            parser.error("this is not the official MVTec AD: " + "; ".join(wrong))
        jobs += [{"dataset": f"mvtec/{c}", "source": ["--folder", str(args.mvtec / c), "--name", f"mvtec/{c}"]}
                 for c in MVTEC]
    only = {s for s in args.only.split(",") if s}
    jobs = [j for j in jobs if (not only or j["dataset"] in only) and (not args.dev_only or j["dataset"] in DEV)]
    if args.shots:      # each size is its own run, named dataset@shots
        jobs = [{**j, "dataset": f"{j['dataset']}@{n}", "shots": int(n)} for j in jobs for n in args.shots.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for job in jobs:
        for candidate in args.candidates.split(","):
            print(f"{time.strftime('%H:%M:%S')} {job['dataset']} {candidate}", flush=True)
            result = run({**job, "candidate": candidate}, args.out, args)
            results.append(result)
            if result.get("failed"):
                print("  FAILED:", result["failed"], "- stopping, so a fault cannot repeat", flush=True)
                (args.out / "summary.md").write_text(summarise(saved(args.out, results)) + "\n")
                return 1
            else:
                print(f"  catch {result['calibrated_recall']:.2f} at false rejects {result['calibrated_frr']:.3f}", flush=True)
            (args.out / "summary.md").write_text(summarise(saved(args.out, results)) + "\n")
    print(summarise(saved(args.out, results)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
