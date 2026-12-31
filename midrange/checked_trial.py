"""Start one benchmark script with the optional shared-host waits enabled."""

import runpy
import sys
from functools import wraps
from pathlib import Path

import quiet

HERE = Path(__file__).resolve().parent


def checked(run, state):
    @wraps(run)
    def request(server, case, *args, **kw):
        quiet.before(case, state)
        return run(server, case, *args, **kw)

    return request


def main():
    # Start a dedicated process for each suite. Install before the suite
    # imports run_one, keeping the original context study unchanged.
    state, script = map(Path, sys.argv[1:3])
    sys.argv = sys.argv[2:]
    sys.path.insert(0, str(HERE.parent / "context"))
    import probe

    probe.run_one = checked(probe.run_one, state)
    if script.resolve() == Path(probe.__file__).resolve():
        probe.main()
    elif script.resolve().parent == HERE:
        runpy.run_path(str(script), run_name="__main__")
    else:
        raise ValueError("Expected a study script")


if __name__ == "__main__":
    main()
