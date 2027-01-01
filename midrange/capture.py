"""Run an isolated study against a private endpoint from its service directory."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBE = HERE.parent / "context/probe.py"
RUNS = {
    "reference": ("main",),
    "dense": ("main", "widths"),
    "draft": ("main", "widths", "audit0", "audit479"),
    "tail": ("main",),
    "full": ("main", "widths", "edits"),
    "split": ("main", "widths", "audit0", "audit479"),
    "seven": ("main", "widths", "audit0", "audit479", "edits"),
    "retained": ("main", "widths", "audit0", "audit479", "edits", "cold"),
    "aligned": ("main", "widths", "audit0", "audit479", "edits"),
}
RUNS["packed"] = (*RUNS["aligned"], "cold", "rotation", "source")
RUNS["recent"] = RUNS["packed"]
RUNS["memo"] = RUNS["followup"] = RUNS["focus"] = (*RUNS["recent"], "inputs")
RUNS["int8"] = RUNS["followup"]
RUNS["edge"] = RUNS["edge8"] = ("endings", "versions", *RUNS["followup"])
RUNS["copies"] = RUNS["copies8"] = RUNS["followup"]
RUNS["focus8"] = RUNS["copies8"]
RUNS["replay"] = ("main", "audit0", "audit479", "rotation")
RUNS["grain"] = ("inputs",)
RUNS["turns"] = ("turns",)
RUNS["dialogue"] = ("dialogue",)
RUNS["roots"] = ("root49", "root65b")
RUNS["offset64"] = RUNS["offset32"] = ("offsets",)
RUNS["offset16"] = ("offsets", "inputs")
RUNS["anchors"] = ("projects",)
RUNS["spread"] = RUNS["isolated"] = ("shift0", "shift1", "shift2")
RUNS["history"] = RUNS["resident"] = RUNS["trio"] = ("rotation", "edits")
RUNS["during"] = ("keep0", "keep1")
RUNS["rows16"] = ("rows",)
RUNS["output8"] = ("confirm", "practice")
RUNS["span"] = RUNS["span8"] = ("proposals",)
RUNS["backoff"] = RUNS["backoff8"] = RUNS["span13"] = RUNS["hint7"] = ("fallback",)
RUNS["byte13"] = RUNS["steady13"] = ("fallback",)
RUNS["within"] = RUNS["within8"] = ("within",)


def plan(profile, validation=False):
    if validation:
        if profile == "trio":
            return ("switches",)
        if profile == "isolated":
            return ("projects",)
        if profile in {
            "followup",
            "int8",
            "copies",
            "copies8",
            "focus",
            "focus8",
            "edge",
            "edge8",
        }:
            return ("confirm", "practice")
        if profile == "recent":
            return ("writing", "functions", "examples", "transfer", "recall", "reverse")
        if profile not in {"reference", "aligned"}:
            raise ValueError("Choose the original service or the selected file service")
        return (
            "cold",
            "rotation",
            "source",
            "patches",
            *(("extra",) if profile != "reference" else ()),
            "confirm",
            *(("pilot", "follow", "second") if profile != "reference" else ()),
        )
    return RUNS[profile]


def arguments(key, profile):
    if key in ("keep0", "keep1"):
        return HERE / "shift_trial.py", ["--block", key[-1], "--during"]
    if key in ("shift0", "shift1", "shift2"):
        return HERE / "shift_trial.py", ["--block", key[-1]]
    if key == "switches":
        return HERE / "switch_trial.py", []
    if key == "projects":
        return HERE / "project_trial.py", ["--anchors"] + (
            ["--reverse"] if profile == "isolated" else []
        )
    if key == "fallback" and profile == "steady13":
        return HERE / "span_trial.py", ["--thirteen", "--keep-file"]
    if key == "fallback":
        return HERE / "span_trial.py", [
            "--thirteen" if profile in ("span13", "byte13") else "--backoff"
        ]
    if key == "proposals":
        return HERE / "span_trial.py", []
    if key in ("root49", "root65b"):
        return HERE / "root_trial.py", (
            ["--size", "65536", "--repeat"] if key == "root65b" else []
        )
    if key == "dialogue":
        return HERE / "dialogue_trial.py", []
    if key == "turns":
        return HERE / "turn_trial.py", []
    if key == "rows":
        return HERE / "rows_trial.py", []
    if key == "offsets":
        return HERE / "offset_trial.py", []
    if key == "versions":
        return HERE / "version_trial.py", []
    if key == "practice":
        return HERE / "function_check.py", []
    if key == "endings":
        return HERE / "end_trial.py", []
    if key == "inputs":
        return HERE / "input_trial.py", []
    if key.startswith("audit"):
        return PROBE, ["audit", "--seed", key[5:]]
    if key == "widths" and profile in (
        "seven",
        "retained",
        "aligned",
        "packed",
        "recent",
        "focus",
        "memo",
        "followup",
        "int8",
        "edge",
        "edge8",
        "copies",
        "copies8",
        "focus8",
    ):
        return HERE / "widths.py", ["--seven"]
    if key in {"writing", "functions"}:
        return HERE / "choice.py", ["writing" if key == "writing" else "edits"]
    if key == "reverse":
        return HERE / "choice.py", ["reverse"]
    if key in {"examples", "transfer"}:
        return HERE / "output_trial.py", [key]
    if key in {"pilot", "follow", "second"}:
        return HERE / "boundary.py", [key]
    if key == "extra":
        return HERE / "patches.py", ["--widths", "7"]
    if key == "cold":
        return HERE / "edits.py", ["--cold"]
    return HERE / (
        {"main": "workload", "source": "source_trials"}.get(key, key) + ".py"
    ), []


def hooks(root):
    if any(
        os.environ.get(k) == "1"
        for k in ("RAKE_WAIT_FOR_BUILD", "RAKE_COOL_GAPS", "RAKE_QUIET")
    ):
        return [str(HERE / "checked_trial.py"), str(root / "holds.log")]
    return []


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("destination", type=Path)
    p.add_argument("--profile", required=True, choices=sorted(RUNS))
    p.add_argument("--validation", action="store_true")
    p.add_argument(
        "--block", type=int, choices=range(3), help="One fresh worker per spread trial"
    )
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        p.error("Choose a simple endpoint name")
    root = args.destination.resolve()
    runs = plan(args.profile, args.validation)
    if (args.profile in ("spread", "isolated", "during") and not args.validation) != (
        args.block is not None
    ):
        p.error("Use --block 0, 1 or 2 only for the spacing trials")
    if args.block is not None:
        if args.block >= len(runs):
            p.error("Choose a block available for this profile")
        runs = (runs[args.block],)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)

    def run(script, name, flags):
        wrapper = []
        if args.profile in {
            "memo",
            "history",
            "resident",
            "trio",
            "replay",
            "followup",
            "focus",
            "int8",
            "edge",
            "edge8",
            "output8",
            "copies",
            "copies8",
            "focus8",
        } and name in {
            "main",
            "widths",
            "edits",
            "cold",
            "source",
            "rotation",
            "confirm",
        }:
            script = HERE / "input_trial.py"
            wrapper = ["--with-cache", name]
        subprocess.run(
            [
                sys.executable,
                "-SB",
                *hooks(root),
                str(script),
                *wrapper,
                args.name,
                str(root / (name + ".trace")),
                *flags,
            ],
            check=True,
        )

    subprocess.run(
        [sys.executable, "-SB", "status9.py", args.name, "--wait", "--memory"],
        check=True,
    )
    if not args.validation or args.profile in {"reference", "trio", "isolated"}:
        run(PROBE, "prime", ["prime"])
    with (root / "stage.gpu").open("x") as out:
        monitor = subprocess.Popen(
            [
                "nvidia-smi",
                (
                    "--query-gpu=timestamp,memory.used,memory.free,temperature.gpu,power.draw,"
                    "clocks.sm,utilization.gpu,clocks_event_reasons.sw_thermal_slowdown"
                ),
                "--format=csv,nounits",
                "-lms",
                "500",
            ],
            stdout=out,
        )
        try:
            for key in runs:
                script, flags = arguments(key, args.profile)
                run(script, key, flags)
                if monitor.poll() is not None:
                    raise RuntimeError("GPU telemetry stopped")
        finally:
            if monitor.poll() is None:
                monitor.terminate()
            monitor.wait()


if __name__ == "__main__":
    main()
