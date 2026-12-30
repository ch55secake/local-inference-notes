"""Smoke-test the exported entry points using a stub engine and synthetic probes."""

import os
import shlex
import shutil
import subprocess
import sys

# The terminal lives inside a temporary extraction. Exercise its real stream
# redirection in a subprocess so the test does not own the parent's stdout.
CLI = r"""
import sys
from types import SimpleNamespace as Obj
import selector
import terminal
called = []
def compatible(engine):
    class Draft:
        def propose(self, batch):
            raise AssertionError("copy hook missing")
    target=Draft()
    engine.target=target
    return target,{k:lambda batch,method=k,**kw: method for k in selector.COPY}
selector.compatible=compatible
def start(widths):
    assert widths == [8, 6, 4]
    print("Stub engine loaded.")
    engine = Obj(get_tokenizer=lambda:None, vllm_config=Obj(model_config=Obj(max_model_len=1536)),
                 has_unfinished_requests=lambda:False)
    return engine, Obj(options={open("list.txt").read().strip():None})
def measure(engine, bank, number, row, arm, k, emit):
    assert not called or number > called[-1]
    called.append(number)
    assert row["temperature"] == (0.7 if row["group"] == "chat" else 0)
    assert (row["group"]=="edit") == (arm.endswith("+input") or arm in selector.COPY)
    if arm in selector.COPY:
        assert k==8 and row["temperature"]==0
        assert bank.apply(arm,[7,7])==0
        assert engine.target.propose(Obj(num_reqs=1),num_speculative_tokens=k)==arm
    elif hasattr(engine,"target"):
        assert "propose" not in vars(engine.target)
    assert row["cap"] <= 1536 - k - 2
    text = row["group"] + " " + str(k)
    emit(text[:1])
    emit(text[1:])
    return dict(reply=text,generated=2,k=k,arm=arm,finish="stop",visible_chunks_ms=[1,2])
terminal.lab.start=start
terminal.lab.render=lambda tok,prompt: [7] * (2000 if "too-long" in prompt else 4)
terminal.lab.measure=measure
terminal.main()
"""

APP = """#!/bin/bash
set -e
test "$1" = -B
test "$2" = "$MOCK_APP/terminal.py"
test "$3" = --interactive
test -f "$PWD/models/q35-4b/config.json"
test -f "$PWD/swift/rake_swift/bank.py"
test "$HF_HUB_OFFLINE" = 1
test "$VLLM_ENABLE_V1_MULTIPROCESSING" = 0
test "$RAKE_PROFILE" = sprint4
test -d "$VLLM_CONFIG_ROOT"
test -d "$TMPDIR"
printf 'Reached the Python entry point\\n'
"""
SMI = """#!/bin/bash
set -eu
case "$1" in
    --query-compute-apps=pid) test "$SITUATION" != other || echo 777 ;;
    --query-gpu=memory.free,utilization.gpu,temperature.gpu)
        case "$SITUATION" in
            hot) echo '12000, 0, 65.1' ;;
            small) echo '5999, 0, 39.45' ;;
            missing) echo '12000, 1, N/A' ;;
            multi) echo '12000, 0, 41.38'; echo '12000, 0, 41.38' ;;
            busy) echo '12000, 4, 41.38' ;;
            *) echo '12000, 0, 41.38' ;;
        esac ;;
    *) exit 6 ;;
esac
"""


def check_stream(app):
    def call(text, *args):
        return subprocess.run(
            [sys.executable, "-SB", "-c", CLI, *args],
            cwd=app,
            input=text,
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )

    result = call(
        "hello\n:code one\n:edit add 1\nx\n:cancel\n:edit add 2\ny\n:end\ntoo-long\nlast\n:quit\n",
        "--interactive",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "chat 4\ncode 4\nedit 8\nchat 4\n"
    assert (
        "Stub engine loaded." in result.stderr
        and "Input leaves no generation room" in result.stderr
    )
    assert result.stderr.count("finish stop") == 4
    result = call("def size(): return 1\n", "--edit", "Change 1 to 2.", "--drafts", "6")
    assert result.returncode == 0 and result.stdout == "edit 6\n"
    for policy in ("weighted", "native"):
        result = call(
            "hello\n:edit change the default\nx = 8\n:end\n:code one\nlast\n:quit\n",
            "--interactive",
            "--copy",
            policy,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout == "chat 4\nedit 8\ncode 4\nchat 4\n"
        assert result.stderr.count(f"{policy} with 8 drafts") == 1
        result = call("x = 1\n", "--edit", "Change 1 to 2.", "--copy", policy)
        assert result.returncode == 0, result.stderr
        assert (
            result.stdout == "edit 8\n" and f"{policy} with 8 drafts" in result.stderr
        )
    for args in (
        ("--code",),
        (),
        ("--edit", "change", "--drafts", "6"),
        ("--edit", "change", "--max-tokens", "1"),
    ):
        result = call("x\n", "--copy", "weighted", *args)
        assert result.returncode != 0 and "Stub engine" not in result.stderr
    empty = call(" ", "--code")
    assert empty.returncode != 0 and "Stub engine" not in empty.stderr


def check_shell(app, folder):
    # This part only runs with ordinary shell tools and a non-root user.
    if (
        not hasattr(os, "geteuid")
        or os.geteuid() == 0
        or not all(shutil.which(n) for n in ("sha256sum", "realpath", "awk", "bash"))
    ):
        return False
    base = folder / "prepared runtime"
    scratch = folder / "scratch"
    scratch.mkdir()
    for d in [
        ".venv/bin",
        ".venv/lib/python3.12/site-packages/nvidia/cu13",
        "headers",
        "engine-cache",
        "models/q35-4b",
        "stub",
    ]:
        (base / d).mkdir(parents=True)
    (base / "models/q35-4b/config.json").write_text("{}")
    for rel, data in [("stub/nvidia-smi", SMI), (".venv/bin/python", APP)]:
        p = base / rel
        p.write_text(data)
        p.chmod(0o700)
    # macOS has no procfs. Keep the actual awk predicates and provide only
    # their synthetic input, even when the replay host happens to be Linux.
    awk = base / "stub/awk"
    awk.write_text("""#!/bin/bash
set -eu
case "${2:-}" in
 /proc/meminfo) echo "MemAvailable: $MOCK_FREE kB" | "$AWK" "$1" ;;
 /proc/mounts) exit 1 ;;
 *) exec "$AWK" "$@" ;;
esac
""")
    awk.chmod(0o700)
    checker = base / "stub/sha256sum"
    # Some non-GNU sha256sum versions lack --status. Use the platform
    # executable with a portable verification argument in that case.
    sha = shutil.which("sha256sum")
    check = subprocess.run(
        [sha, "-c", "--status", "SHA256SUMS"],
        cwd=app,
        capture_output=True,
        timeout=10,
        check=False,
    )
    if check.returncode:
        checker.write_text(
            "#!/bin/bash\nexec " + shlex.quote(sha) + " -c SHA256SUMS >/dev/null\n"
        )
        checker.chmod(0o700)
    for case in (
        "other",
        "busy",
        "hot",
        "small",
        "memory",
        "multi",
        "missing",
        "ready",
    ):
        env = dict(
            os.environ,
            PATH=str(base / "stub") + ":" + os.environ["PATH"],
            QWEN_HOME=str(base),
            TMPDIR=str(scratch),
            MOCK_APP=str(app.resolve()),
            AWK=shutil.which("awk"),
            SITUATION=case,
            MOCK_FREE="1000000" if case == "memory" else "8000000",
        )
        result = subprocess.run(
            ["bash", "console.sh", "--interactive"],
            cwd=app,
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert result.returncode == (0 if case == "ready" else 3), (
            case,
            result.returncode,
            result.stderr,
        )
        assert (result.stdout == "Reached the Python entry point\n") == (
            case == "ready"
        )
        assert not list(scratch.iterdir())
    return True
