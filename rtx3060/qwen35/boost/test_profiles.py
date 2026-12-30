"""Offline checks for the Swift verifier selection and launcher guards."""

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

BASE = Path(__file__).resolve().parent
INSTALL = BASE / "installed"
hook = INSTALL / "swift" / "rake_swift" / "on_demand.py"
spec = importlib.util.spec_from_file_location("switch_test", hook)
switch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(switch)


def params(**updates):
    d = {
        "extra_args": {"rake_quick": 1},
        "temperature": 0.7,
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "repetition_penalty": 1.0,
        "watermarking": None,
        "structured_outputs": None,
        "logprobs": None,
        "prompt_logprobs": None,
        "allowed_token_ids": None,
        "bad_words": None,
        "logit_bias": None,
        "n": 1,
    }
    d.update(updates)
    return SimpleNamespace(**d)


class SwitchTests(unittest.TestCase):
    def test_regular_and_constrained_calls(self):
        self.assertTrue(switch.eligible(params()))
        for changes in (
            {"extra_args": None},
            {"extra_args": {}},
            {"extra_args": {"rake_quick": "0"}},
            {"temperature": 0.0},
            {"structured_outputs": object()},
            {"n": 2},
            {"logprobs": 3},
            {"top_k": 2},
            {"top_p": 0.9},
            {"presence_penalty": 0.1},
            {"logit_bias": {11: 4}},
            {"allowed_token_ids": [10]},
            {"watermarking": True},
        ):
            with self.subTest(changes=changes):
                self.assertFalse(switch.eligible(params(**changes)))

    def test_verifier_not_mutated(self):
        class State:
            max_num_reqs = 2

            def add_request(self, req_idx, sampling_params):
                return "added"

        class Verifier:
            use_block_verification = True
            num_speculative_steps = 4
            watermark_key = None
            enable_adaptive_verification = False
            fly_window_size = 0

            def _verify(self, a, b, c, d, e, f, idx_mapping_np):
                return self.use_block_verification, self.fly_window_size

        modules = {
            "vllm.v1.worker.gpu.sample.states": SimpleNamespace(SamplingStates=State),
            "vllm.v1.worker.gpu.spec_decode.rejection_sampler": SimpleNamespace(
                RejectionSampler=Verifier
            ),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(switch, "version", return_value="0.36.0"),
        ):
            switch.install()
            first = Verifier._verify
            switch.install()
            self.assertIs(first, Verifier._verify)
        state = State()
        v = Verifier()
        v.sampler = SimpleNamespace(sampling_states=state)

        def run(*indices):
            return v._verify(None, None, None, None, None, None, indices)

        self.assertEqual(run(0), (True, 0))
        self.assertEqual(state.add_request(0, params()), "added")
        self.assertEqual(run(0), (False, 1))
        self.assertTrue(v.use_block_verification)
        self.assertEqual(v.fly_window_size, 0)
        for ids in ((1,), (0, 1), (-1,), (2,), ()):
            self.assertEqual(run(*ids), (True, 0))
        state.add_request(0, params(extra_args=None))
        self.assertEqual(run(0), (True, 0))
        state.add_request(1, params())
        self.assertEqual(run(1), (False, 1))
        state.add_request(1, params(temperature=0.0))
        self.assertEqual(run(1), (True, 0))

    def test_pinned_release(self):
        with (
            patch.object(switch, "version", return_value="0.35.0"),
            self.assertRaises(RuntimeError),
        ):
            switch.install()

    def test_launcher_input(self):
        for args in (
            [],
            ["../bad", "swift"],
            ["demo", "fake"],
            ["demo", "swift", "extra"],
        ):
            result = subprocess.run(
                ["bash", str(INSTALL / "chat9.sh"), *args],
                capture_output=True,
                check=False,
                timeout=5,
            )
            self.assertEqual(result.returncode, 2)

    def test_shell(self):
        for f in INSTALL.rglob("*.sh"):
            subprocess.run(["bash", "-n", str(f)], check=True, timeout=5)


if __name__ == "__main__":
    unittest.main()
