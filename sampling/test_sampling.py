"""CPU checks for the draft temperature intervention and held-out comparison."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import writing
from writing import sampler_trial as trial


class State:
    def __init__(self):
        self.draft_temperature_scale = 0.8
        self.temperature = NS(np=[0])
        self.draft_temperature = NS(np=[0])

    def add_request(self, index, temp):
        self.temperature.np[index] = temp
        self.draft_temperature.np[index] = temp * self.draft_temperature_scale


class Tests(unittest.TestCase):
    def test_sensor_gap(self):
        from assess import missing_samples

        rows = [
            {"case": key, "epoch": start, "e2e_ms": 500}
            for key, start in [("a", 0), ("b", 0.6), ("b", 3.5), ("c", 5)]
        ]
        self.assertEqual(missing_samples(rows, [(0,), (1,), (5,), (5.5,)]), {"b"})
        self.assertFalse(missing_samples(rows, [(0,), (1,), (3,), (5,), (5.5,)]))

    def test_repeated(self):
        from assess import repeated

        self.assertEqual(repeated("one two three")["windows"], 0)
        runs = repeated("a b c a B c a b C", n=3)
        self.assertEqual(runs["windows"], 7)
        self.assertEqual(runs["duplicates"], 4)
        self.assertEqual(runs["most_frequent"], 3)

    def test_plan(self):
        items, _, _ = writing.load()
        pilot = list(trial.plan(items))
        self.assertEqual(len(pilot), 30)
        self.assertTrue(
            all(r["group"] == "pilot" and len(order) == 4 for r, order, _ in pilot)
        )
        obs = [
            {
                "group": "pilot",
                "scale_name": k,
                "generated": 31,
                "counts": {"drafts": n},
            }
            for k, n in (("cool", 12), ("stock", 8), ("mid", 11), ("same", 13))
        ]
        other = trial.candidate(obs)
        self.assertEqual(other, "mid")
        follow = list(trial.plan(items, other))
        self.assertEqual(len(follow), 108)
        self.assertEqual({r["group"] for r, _, _ in follow}, {"writing", "checks"})
        for r, order, rep in follow:
            if rep == 0:
                match = [
                    (m, q) for m, q, i in follow if m["case"] == r["case"] and i == 1
                ]
                self.assertEqual(
                    match,
                    [
                        (
                            dict(r, seed=r["seed"] + trial.SEED_DELTA),
                            tuple(reversed(order)),
                        )
                    ],
                )

    def test_control(self):
        s = State()
        model = NS(
            rejection_sampler=NS(use_block_verification=True, fly_window_size=0),
            sampler=NS(sampling_states=s),
            speculator=NS(),
        )
        engine = NS(
            model_executor=NS(driver_worker=NS(worker=NS(model_runner=model))),
            has_unfinished_requests=lambda: False,
        )

        def simulate(engine, bank, n, item, arm, k):
            self.assertEqual((arm, k), ("english", 4))
            s.add_request(0, item["temperature"])
            return {}

        with patch.object(trial.lab, "measure", simulate):
            for key, v in trial.SCALES.items():
                r = trial.calibrate(engine, None, 1, {"temperature": 0.7}, key)
                self.assertEqual(r["temperatures"], [0.7, v * 0.7])
                self.assertEqual(s.draft_temperature_scale, 0.8)
                self.assertNotIn("add_request", vars(s))
            with self.assertRaises(RuntimeError):
                trial.calibrate(engine, None, 1, {"temperature": 0}, "same")
        with (
            patch.object(trial.lab, "measure", side_effect=TimeoutError),
            self.assertRaises(TimeoutError),
        ):
            trial.calibrate(engine, None, 1, {"temperature": 0.7}, "mid")
        self.assertEqual(s.draft_temperature_scale, 0.8)
        self.assertNotIn("add_request", vars(s))
