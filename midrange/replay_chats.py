"""Fix the history of two terminal clients to a previously recorded conversation."""

import hashlib
import json
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
BASELINE = HERE.parent.parent / "room90/growing/commands.jsonl"


def recorded():
    data = BASELINE.read_bytes()
    rows = [json.loads(s) for s in data.splitlines()]
    if len(rows) != 34:
        raise ValueError("Need the complete two-chat reference")
    return rows, hashlib.sha256(data).hexdigest()


def client(label):
    # Only this isolated terminal process sees the new commit function.
    sys.path.insert(0, str(Path.cwd()))
    from dialog import Conversation

    commit = Conversation.commit
    entries = [r for r in recorded()[0] if r["size"] == label]

    def save(self, turns, _generated):
        if len(turns) != 1 + len(self.history) or not self.chat:
            raise ValueError("Unexpected history")
        r = entries[len(turns) // 2]
        prompt = (self.prefix if not self.history else "") + r["prompt"]
        if turns[-1] != {"role": "user", "content": prompt}:
            raise ValueError("The next question differs from the recording")
        commit(self, turns, r["reply"])

    Conversation.commit = save
    sys.argv = ["ask9.py", *sys.argv[3:]]
    runpy.run_path("ask9.py", run_name="__main__")


def run():
    import growing_trial
    import pair_trial

    original = pair_trial.command
    receive = pair_trial.history_trial.receive
    entries, source_sha = recorded()
    reference = iter(entries)

    def command(server, path, keep):
        label = path.stem.split("-")[-1]
        if label not in ("A", "B") or not keep:
            raise ValueError("Both terminals need file priority")
        exe, switch, main, *rest = original(server, path, keep)
        if main != "ask9.py":
            raise ValueError(main)
        return [exe, switch, str(HERE), "--client", label, *rest]

    def next_turn(proc, out, offset):
        fields, generated, log = receive(proc, out, offset)
        prior = next(reference)
        if fields["input"] != prior["input"]:
            raise ValueError("Different input length")
        # The unmodified driver appends 'reply' to its history. Preserve the
        # streamed text separately and score only the actual generated answer.
        fields["actual_reply"] = generated
        fields["source_sha256"] = source_sha
        return fields, prior["reply"], log

    pair_trial.command = command
    pair_trial.history_trial.receive = next_turn
    growing_trial.main()
    if next(reference, None) is not None:
        raise ValueError("Incomplete replay")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--client"]:
        client(sys.argv[2])
    else:
        run()
