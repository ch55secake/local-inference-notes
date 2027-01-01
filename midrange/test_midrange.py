"""CPU-only checks for the file client, package, and benchmark design."""

import ast
import csv
import hashlib
import importlib.util
import io
import itertools
import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import active_files
import active_states
import admission
import anchors
import arrange_stats
import arrange_trial
import backoff
import begin_cases
import begin_client
import begin_stats
import begin_trial
import board
import body_trial
import boundary
import capture
import check_client
import checked_trial
import choice
import client_trials
import copy_toggle
import declaration_stats
import dialogue_trial
import edit_cases
import edit_session
import edit_stats
import edits
import elapsed
import end_trial
import file_end
import fragments
import frame_stats
import frame_trial
import gpu_stats
import growing_stats
import growing_trial
import history_trial
import index_trial
import input_trial
import last_rows
import locate_trial
import midpoint
import mixed_commands
import mixed_stats
import name_prefill
import name_stats
import name_trial
import offset_stats
import offset_trial
import output_trial
import pack_context
import pack_trial
import page_copy
import pair_large
import pair_repeat
import pair_stats
import pair_trial
import paired
import patches
import paths
import placement
import preload9
import preload_trial
import profile_builder
import project_trial
import protect_file
import protect_trial
import quiet
import recall
import recent
import recheck_trial
import refresh
import repeat_query
import replay_tail
import resident
import revisits
import root_stats
import root_trial
import rows_stats
import rows_trial
import scope
import shared_run
import shift_stats
import shift_trial
import source_proposals
import source_trials
import span_stats
import span_trial
import switch_trial
import target
import temperatures
import text_blocks
import try_edit
import try_file
import try_projects
import turn_client
import turn_stats
import turn_trial
import version_trial
import weak_match
import within
from probe import source
from reload_file import FileSession


class Crossover(unittest.TestCase):
    def test_private_switch(self):
        from functools import wraps

        def original(view, ids):
            return SimpleNamespace(shape=(3, 12))

        @wraps(original)
        def ordered(view, ids):
            return SimpleNamespace(shape=(3, 2))

        with (
            tempfile.TemporaryDirectory() as tmp,
            copy_toggle.control(Path(tmp)) as stats,
            copy_toggle.control(Path(tmp)) as worker,
        ):
            planner = copy_toggle.instrument(ordered, worker)
            view = SimpleNamespace(shape=(4, 3, 2), element_size=lambda: 2)
            ids = SimpleNamespace(shape=(2, 2))
            planner(view, ids)
            self.assertEqual(copy_toggle.COUNTERS.unpack_from(stats), (0, 1, 12, 24, 0))
            copy_toggle.COUNTERS.pack_into(stats, 0, 1, 0, 0, 0, 0)
            planner(view, ids)
            planner(view, ids)
            self.assertEqual(copy_toggle.COUNTERS.unpack_from(stats), (1, 2, 4, 48, 2))

    def test_schedule(self):
        for n in within.SIZES:
            self.assertEqual(within.length(n) % 1152, 32)
            self.assertLess(abs(within.length(n) + 64 - n), 1024)
            transcript = list(within.copy_order(n))[2:]
            self.assertEqual(len(transcript), 12)
            for drafts in (4, 7):
                for slot in (0, 1):
                    self.assertEqual(
                        sum(s == slot and k == drafts for _, s, k in transcript), 3
                    )
            cases = list(within.design(n))
            self.assertEqual(len(cases), 52)
            for delta in (0, 64):
                for slot in (0, 1):
                    selected = [
                        flag
                        for trial, d, i, flag in cases
                        if d == delta and i == slot and trial >= 0
                    ]
                    self.assertEqual(len(selected), 12)
                    self.assertEqual(sum(selected), 6)
            for _, pair in itertools.groupby(cases[4:], key=lambda x: x[:2]):
                self.assertEqual(sorted(x[-1] for x in pair), [False, True])


class PageCopy(unittest.TestCase):
    def test_transposed_and_padded(self):
        def offsets(shape, strides):
            return sorted(
                sum(a * b for a, b in zip(coord, strides, strict=True))
                for coord in itertools.product(*(range(d) for d in shape))
            )

        sizes, pitches = (1, 2, 3, 5), (430, 15, 5, 1)
        for perm in itertools.permutations(range(4)):
            shape = (5, *(sizes[i] for i in perm))
            strides = (37, *(pitches[i] for i in perm))
            axes = page_copy.order(shape, strides) or tuple(range(len(shape)))
            self.assertEqual(axes[0], 0)
            new_shape, new_stride = [
                tuple(s[i] for i in axes) for s in (shape, strides)
            ]
            self.assertEqual(page_copy.runs_per_page(new_shape, new_stride), 1)
            self.assertEqual(offsets(shape, strides), offsets(new_shape, new_stride))
            self.assertEqual(
                offsets(new_shape, new_stride),
                [37 * b + i for b in range(5) for i in range(30)],
            )

    def test_dense_copy_and_fallback(self):
        for length, size in [(576, 512), (1152, 520)]:
            pitch = length * size * 4
            shape = (5, 1, 4, length, size)
            strides = (pitch, pitch, size, size * 4, 1)
            self.assertEqual(page_copy.order(shape, strides), (0, 1, 3, 2, 4))
            self.assertEqual(page_copy.runs_per_page(shape, strides), 4 * length)
        for shape, strides in [
            ((2, 12), (12, 1)),
            ((2, 3, 4), (12, 4, 1)),
            ((2, 3, 4), (11, 1, 3)),
            ((2, 3, 4), (16, 1, 4)),
            ((2, 3, 4), (16, 1, -3)),
            ((2, 3, 4), (16, 0, 3)),
            ((2, 3, 4), (16, 1, 2)),
            ((2, 0, 4), (16, 1, 3)),
        ]:
            self.assertIsNone(page_copy.order(shape, strides))


class Checkpoints(unittest.TestCase):
    def test_aligned(self):
        for start in (0, 576, 28224, 60480):
            for blocks in range(2, 18):
                end = start + blocks * 576
                pt = midpoint.interior(start, end, 576)
                self.assertTrue(start < pt < end)
                self.assertEqual(pt % 576, 0)
                wait = (pt - start) ** 2 + (end - pt) ** 2
                for x in range(start + 576, end, 576):
                    self.assertLessEqual(wait, (x - start) ** 2 + (end - x) ** 2)

    def test_skip_short_or_unaligned(self):
        for args in [(64, 4032, 576), (0, 576, 576), (0, 4150, 576), (1, 1, 0)]:
            self.assertEqual(midpoint.interior(*args), 0)


class Refresh(unittest.TestCase):
    def test_fine_hits_are_not_refreshed(self):
        self.assertFalse(refresh.eligible(65536, 576, 64))
        self.assertFalse(refresh.eligible(65472, 576, 64))
        self.assertFalse(refresh.eligible(576, 576, 64))
        self.assertFalse(refresh.eligible(62208, 576, 128))
        self.assertTrue(refresh.eligible(62208, 576, 64))

    def test_other_states_do_not_move(self):
        blocks = [
            SimpleNamespace(block_id=i, is_null=i == 0, ref_cnt=int(i == 3))
            for i in range(7)
        ]
        queue = [0, 1, 2, 4, 5, 6]

        class Pool:
            def get_cached_block(self, key, group):
                self.last_group = group
                return None if key == -1 else [blocks[key]]

            def touch(self, found):
                for b in found:
                    queue.remove(b.block_id)
                    b.ref_cnt += 1

            def free_blocks(self, found):
                for b in found:
                    queue.append(b.block_id)
                    b.ref_cnt -= 1

            def get_num_free_blocks(self):
                return len(queue)

            def is_block_unmaterialized(self, b):
                return b.block_id == 4

        pool = Pool()
        hashes = [0, 1, -1, 2, 3, 4, 2, 5, 6]
        count = refresh.refresh(pool, hashes, [11], 7)
        self.assertEqual(count, 2)
        self.assertEqual(pool.last_group, [11])
        self.assertEqual(queue, [0, 4, 5, 6, 1, 2])
        self.assertEqual([b.ref_cnt for b in blocks], [0, 0, 0, 1, 0, 0, 0])


class Admission(unittest.TestCase):
    def make_pool(self):
        state = [
            SimpleNamespace(
                block_hash_num_tokens=i * 576,
                prev_free_block=object(),
                ref_cnt=0,
                is_null=False,
            )
            for i in range(1, 33)
        ]
        lowered = []

        class Pool:
            hash_block_size = 64

            def get_cached_block(self, key, group):
                if key % 9 != 0 or group != [3]:
                    raise AssertionError("Unexpected checkpoint hash")
                return [state[key // 9 - 1]]

            def is_block_unmaterialized(self, b):
                return b is state[2]

            def deprioritize_blocks(self, blocks):
                lowered.extend(b.block_hash_num_tokens // 576 for b in blocks)

            def get_num_free_blocks(self):
                return 32

        state[0].is_null = True
        state[1].ref_cnt = 1
        state[3].prev_free_block = None
        state[4].block_hash_num_tokens -= 64
        pool = Pool()
        return pool, lowered

    def test_protect_tail_and_other_requests(self):
        pool, lowered = self.make_pool()
        manager = SimpleNamespace(
            block_pool=pool, kv_cache_group_id=3, block_size=576, _rake_reported=True
        )
        request = SimpleNamespace(
            num_prompt_tokens=32 * 576, request_id="a", block_hashes=list(range(1, 289))
        )
        admission.track(manager, request, 7 * 576)
        self.assertEqual(lowered, [])
        admission.track(manager, request, 0)
        admission.track(manager, request, 7 * 576)
        self.assertEqual(lowered, [6, 7])
        admission.track(manager, request, 7 * 576)
        self.assertEqual(lowered, [6, 7])
        request.request_id = "b"
        admission.track(manager, request, 14 * 576)
        self.assertEqual(lowered, [6, 7])
        request.request_id = "a"
        admission.track(manager, request, 31 * 576)
        self.assertEqual(lowered, list(range(6, 31)))
        admission.track(manager, request, 32 * 576)
        self.assertEqual(lowered, list(range(6, 31)))

    def test_unsupported_geometry(self):
        pool, lowered = self.make_pool()
        self.assertEqual(
            admission.lower_priority(
                pool, 3, list(range(1, 289)), 512, 8192, 32768, set()
            ),
            0,
        )
        self.assertFalse(lowered)


class PreviousFile(unittest.TestCase):
    def setUp(self):
        self.request = SimpleNamespace(
            num_prompt_tokens=32768, block_hashes=list(range(1, 513))
        )
        self.items = {}
        self.queue = []
        for key in range(9, 512, 9):
            self.items[key, 0] = self.block()
        for key in (504, 511):
            for group in range(1, 4):
                self.items[key, group] = self.block()
        self.items[511, 0] = self.block()
        self.hash_block_size = 64
        self.touched = []
        self.pending = None

    def block(self):
        b = SimpleNamespace(
            block_id=len(self.queue), ref_cnt=0, is_null=False, prev_free_block=object()
        )
        self.queue.append(b.block_id)
        return b

    def get_cached_block(self, key, groups):
        matched = [self.items.get((key, g)) for g in groups]
        return matched if all(matched) else None

    def get_num_free_blocks(self):
        return len(self.queue)

    def is_block_unmaterialized(self, b):
        return b is self.pending

    def touch(self, blocks):
        for b in blocks:
            self.queue.remove(b.block_id)
            self.touched.append(b.block_id)
            b.ref_cnt += 1

    def free_blocks(self, blocks):
        for b in blocks:
            self.queue.append(b.block_id)
            b.ref_cnt -= 1

    def remember(self):
        return recent.remember(self, self.request, [0], [1, 2, 3])

    def test_complete_path(self):
        group, path = self.remember()
        self.assertEqual(group, 1)
        self.assertEqual(len(path), 59)
        self.assertEqual(path[-2:], [(511, [1, 2, 3]), (504, [1, 2, 3])])
        self.assertEqual(recent.promote(self, path), 63)
        self.assertEqual(sorted(self.touched), list(range(63)))
        self.assertEqual(len(self.queue), 63)
        self.assertTrue(all(not b.ref_cnt for b in self.items.values()))

    def test_skip_unavailable(self):
        _, path = self.remember()
        self.pending = self.items[511, 2]
        self.assertEqual(recent.promote(self, path), 0)
        self.pending = None
        del self.items[117, 0]
        self.assertEqual(recent.promote(self, path), 0)
        self.assertFalse(self.touched)
        self.request.num_prompt_tokens = 140000
        self.assertIsNone(self.remember())

    def test_active_and_aliased(self):
        _, path = self.remember()
        active = self.items[27, 0]
        active.ref_cnt = 1
        self.queue.remove(active.block_id)
        self.assertEqual(recent.promote(self, path + path), 62)
        self.assertNotIn(active.block_id, self.touched)
        self.assertEqual(active.ref_cnt, 1)


class OlderFiles(unittest.TestCase):
    def setUp(self):
        self.available = set()
        self.promoted = []
        self._rake_previous = None
        self._rake_files = []
        self.num_gpu_blocks = 295

    def get_cached_block(self, key, recurrent):
        self.assertEqual(recurrent, [1, 2, 3])
        return [1, 2, 3] if key in self.available else None

    def key(self, label, n=114):
        return SimpleNamespace(
            block_hashes=[(label, i + 1) for i in range(n * 9)],
            num_prompt_tokens=n * 576,
        )

    def visited(self, label, n=114):
        req = self.key(label, n)
        full = [((label, i * 9), [0]) for i in range(1, n + 1)]
        full.append((full[-1][0], [1, 2, 3]))
        self._rake_previous = (1, full)
        self.available.update((label, mid * 9) for mid in (16, 31, 63, 76, 99))
        revisits.save(self, req, self._rake_previous, 576, 9)

    def call(self, label, failed=False):
        def promote(pool, path):
            self.assertIs(pool, self)
            self.promoted.append((path[-1][0], len(path)))
            if failed and len(self.promoted) == 1:
                return 0
            return len(path)

        self.promoted.clear()
        return revisits.promote_return(
            self, self.key(label), self._rake_previous[1], 9, promote
        )

    def test_no_touch_on_earlier_revision(self):
        self.visited("A")
        self.call("A")
        self.assertEqual(self.promoted, [(("A", 1026), 115)])
        self.call("B")
        self.assertEqual(self.promoted, [(("A", 567), 1), (("A", 1026), 115)])
        self.visited("B")
        self.call("C")
        self.assertEqual(self.promoted, [(("B", 567), 1), (("B", 1026), 115)])

    def test_three_files(self):
        for name in "ABAB":
            self.visited(name)
        self.assertTrue(all(r.returned for r in self._rake_files))
        self.call("C")
        self.assertEqual(self.promoted, [(("A", 567), 64), (("B", 1026), 115)])
        self.visited("C", 57)
        self.visited("B")
        self.call("A")
        self.assertEqual(self.promoted, [(("B", 567), 64), (("C", 513), 58)])
        self.call("A", failed=True)
        self.assertEqual(self.promoted[-1], (("B", 1026), 115))
        self.visited("D")
        self.assertEqual([i.key[0] for i in self._rake_files], list("DBC"))

    def test_independent_rotation(self):
        plan = list(switch_trial.schedule())
        self.assertEqual(len(plan), 36)
        self.assertEqual(len({x["case"] for x in plan}), 36)
        self.assertEqual(
            [plan[i]["policy"] for i in [0, 9, 18, 27]], ["one", "two", "two", "one"]
        )
        for start in (0, 18):
            rows = plan[start : start + 18]
            self.assertEqual(
                sum(x["size"] for x in rows[:9] if x["visit"] == 1), 163840
            )
            for first, second in zip(rows[:9], rows[9:], strict=True):
                self.assertNotEqual(first["salt"], second["salt"])
                for k in ("document", "trial", "size", "step", "visit", "kind"):
                    self.assertEqual(first[k], second[k])
            self.assertEqual(
                sorted([r["visit"] for r in rows[:9]]), [1] * 3 + [2] * 3 + [3] * 3
            )

    def test_project_visits(self):
        rows = list(project_trial.schedule(source_trials.collect()))
        self.assertEqual(len(rows), 18)
        self.assertEqual([d["policy"] for d, *_ in rows], ["two"] * 9 + ["one"] * 9)
        for i, (left, right) in enumerate(zip(rows[:9], rows[9:], strict=True)):
            d, body, question, answer = left
            self.assertEqual(d["document"], "ABC"[i % 3])
            self.assertEqual(d["phase"], ("before", "edit", "restore")[i // 3])
            self.assertEqual(answer, "283" if d["phase"] == "edit" else "120")
            self.assertEqual((body, question, answer), right[1:])
            self.assertNotEqual(d["salt"], right[0]["salt"])
            if d["phase"] == "restore":
                self.assertEqual(rows[i - 6][1], body)
                self.assertNotEqual(rows[i - 3][1], body)

    def test_uniform_page_placement_against_all_subsets(self):
        for end in range(1, 10):
            for n in range(end):
                for points in itertools.combinations(range(1, end), n):
                    for limit in range(5):

                        def cost(xs, end=end):
                            return sum(
                                (y - x) ** 2
                                for x, y in itertools.pairwise((0, *xs, end))
                            )

                        feasible = itertools.combinations(points, min(n, limit))
                        expected = min(
                            feasible, key=lambda xs, cost=cost: (cost(xs), xs)
                        )
                        self.assertEqual(placement.select(points, end, limit), expected)
        self.assertEqual(placement.select(range(1, 100), 100, 4), (20, 40, 60, 80))
        for args in [([0], 20, 4), ([21], 20, 1), ([], 0, 2), ([], 42, -2)]:
            with self.assertRaises(ValueError):
                placement.select(*args)

    def test_spacing_trace(self):
        # 20 pages and three retained states lead to four equal gaps.
        markers = "20 3 3 1,5,6,10,11,14,15,19 5,10,15\n"
        rows = [{"policy": "spread", "case": "open"}]
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "shift0.check"
            log.write_text("extra 3 3 3\nsaved 57 0 0 329\n")
            picks = log.with_suffix(".placements")
            picks.write_text(markers * 2)
            checked = list(shift_stats.audit(log, rows))
            self.assertEqual(len(checked), 2)
            self.assertEqual(checked[0]["spread_expected_pages"], 2.5)
            for faulty in [
                markers.replace(" 5,10,15", " 1,10,15"),
                markers.replace("20 3 3", "20 3 2"),
                markers + markers,
            ]:
                picks.write_text(markers + faulty)
                with self.assertRaises((ValueError, AssertionError)):
                    list(shift_stats.audit(log, rows))

    def test_coverage_uses_the_preceding_file(self):
        rows = [
            {
                "case": str(i),
                "policy": "spread",
                "document": "ABC"[i % 3],
                "visit": i // 3 + 1,
                "prefix": 5900,
                "input_tokens": 32768,
                "reused": 0,
            }
            for i in range(9)
        ]
        decisions = [
            {
                "case": str(i),
                "path": "older",
                "pages": 57,
                "positions": f"{p} 20 31 50",
                "chosen": "20 31 50",
                "available": 4,
            }
            for i in (2, 3, 4)
            for p in (i, 10, 11)
        ]
        tests = list(shift_stats.coverage(rows, decisions))
        self.assertEqual([r["initial_before"] for r in tests], [1152, 1728, 2304])
        self.assertTrue(
            all(r["chosen_before"] == r["final_before"] == 0 for r in tests)
        )
        decisions[1]["pages"] = 59
        with self.assertRaises(ValueError):
            list(shift_stats.coverage(rows, decisions))

    def test_spaced_states_match_real_candidates(self):
        self.visited("A")
        self.visited("B")
        calls = []

        def touch(cache, path):
            [(key, _)] = path
            self.assertIn(key, self.available)
            calls.append(key)
            return 3

        for cap in (0, 1, 3, 4):
            counts = placement.refresh(
                self, self._rake_files, self.num_gpu_blocks - 6 * cap, touch, False
            )
            self.assertEqual(counts, [cap, cap])
            ideal = placement.select([16, 31, 63, 76, 99], 114, cap)
            self.assertEqual(calls, [(doc, n * 9) for doc in "AB" for n in ideal])
            calls.clear()

    def test_prefill_keeps_only_reached_states(self):
        from types import ModuleType

        self.hash_block_size = 64
        self.num_gpu_blocks = 329
        self.visited("A", 57)
        self.visited("B", 86)
        prev = self._rake_previous[1]
        req = self.key("C")
        req.sampling_params = SimpleNamespace(extra_args={"rake_anchors": "spread"})
        self.available.update(("C", p * 9) for p in (7, 14, 21, 28, 35, 42, 84, 98))

        def touch(pool, path):
            self.assertIs(pool, self)
            [(key, groups)] = path
            self.assertEqual(groups, [1, 2, 3])
            self.assertIn(key, self.available)
            self.promoted.append(key)
            return 3

        with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules):
            root = Path(d) / "run"
            profile_builder.assemble(root, **profile_builder.PROFILES["during"])
            manifest = hashlib.sha256((root / "SHA256SUMS").read_bytes()).hexdigest()
            for i in range(2):
                observed = profile_builder.HERE / "data" / f"during{i}" / "manifest.txt"
                if observed.exists():
                    self.assertEqual(
                        observed.read_text().strip(), manifest + "  SHA256SUMS"
                    )
            package = ModuleType("exercise")
            package.__path__ = [str(root / "swift/rake_swift")]
            sys.modules["exercise"] = package
            worker = importlib.import_module("exercise.active_states")
            worker.prefill(self, req, prev, 9, 42 * 576, touch)
            self.assertFalse(self.promoted)
            req.sampling_params.extra_args["rake_anchors"] = "during"
            worker.prefill(self, req, prev, 9, 42 * 576, touch)
            expect = placement.select([7, 14, 21, 28, 35, 42], 114, 4)
            self.assertEqual(self.promoted, [("C", p * 9) for p in expect])
            self.num_gpu_blocks = 305
            self.promoted.clear()
            worker.prefill(self, req, prev, 9, 42 * 576, touch)
            self.assertFalse(self.promoted)
        for gap in range(-1, 55):
            expected = min(4, max(0, (gap - 24) // 3))
            self.assertEqual(active_states.allowance(329, 329 - gap, 2), expected)

    def test_two_prefill_orders(self):
        for i in range(2):
            files = {
                trial: (*source(f"R{trial}-{n}", 130), 130)
                for n, trial, _, _ in shift_trial.design(i, True)
            }
            stages = list(shift_trial.schedule(i, files, True))
            self.assertEqual(len(stages), 18)
            self.assertEqual(stages[0][0]["policy"], shift_trial.DURING_POLICIES[i])
            self.assertNotEqual(stages[0][0]["salt"], stages[9][0]["salt"])
            for first, second in zip(stages[:9], stages[9:], strict=True):
                self.assertEqual(first[1:], second[1:])
                self.assertIn(first[3], first[1])

    def test_interleaved_holdouts(self):
        first = []
        keys = set()
        for block in range(3):
            files = {
                trial: (*source(f"R{trial}-{n}", 130), 130)
                for n, trial, _, _ in shift_trial.design(block)
            }
            cases = list(shift_trial.schedule(block, files))
            first.append(cases[0][0]["policy"])
            self.assertEqual(len(cases), 27)
            self.assertEqual(len({r[0]["salt"] for r in cases}), 3)
            for i in range(9):
                row, b, suffix, answer, before = cases[i]
                self.assertNotIn(row["case"], keys)
                keys.add(row["case"])
                self.assertEqual(cases[i + 9][1:], cases[i + 18][1:])
                self.assertEqual((b, suffix, answer, before), cases[i + 9][1:])
                self.assertIn(answer, b)
                if 3 <= i < 6:
                    self.assertNotIn(answer, cases[i - 3][1])
                    self.assertTrue(b.startswith(before))
                    self.assertTrue(cases[i - 3][1].startswith(before))
                    self.assertEqual(b, cases[i + 3][1])
        self.assertEqual(tuple(first), shift_trial.POLICIES)

    def test_namespace_switch_clears_only_priority(self):
        self.visited("A")
        states = self.available.copy()
        previous = self._rake_previous
        scope.enter(self, SimpleNamespace(cache_salt=None))
        self.assertIs(self._rake_previous, previous)
        scope.enter(self, SimpleNamespace(cache_salt="cold"))
        self.assertIsNone(self._rake_previous)
        self.assertEqual(self._rake_files, [])
        self.assertEqual(self.available, states)
        self.visited("B")
        scope.enter(self, SimpleNamespace(cache_salt="cold"))
        self.assertEqual(len(self._rake_files), 1)
        scope.enter(self, SimpleNamespace(cache_salt="new"))
        self.assertFalse(self._rake_files)
        self.visited("C")
        scope.enter(self, SimpleNamespace(cache_salt=None))
        self.assertIsNone(self._rake_previous)
        self.assertFalse(self._rake_files)

    def test_anchor_schedule(self):
        rows = list(
            project_trial.schedule(source_trials.collect(), project_trial.POLICIES)
        )
        self.assertEqual(len(rows), 27)
        for a, b, c in zip(rows[:9], rows[9:18], rows[18:], strict=True):
            self.assertEqual(a[1:], b[1:])
            self.assertEqual(c[1:], b[1:])
            self.assertEqual(
                [r[0]["policy"] for r in (a, b, c)], ["two", "anchors", "one"]
            )
            self.assertEqual(len({r[0]["salt"] for r in (a, b, c)}), 3)

    def test_anchor_limits(self):
        self.visited("A")
        self.visited("B")
        for k in ("A", "B"):
            self.available.add((k, 114 * 9))

        def promote(pool, entries):
            self.assertIs(pool, self)
            [(key, groups)] = entries
            self.assertEqual(groups, [1, 2, 3])
            self.assertIn(key, self.available)
            self.assertNotEqual(key[1], 114 * 9)
            self.promoted.append(key)
            return 3

        for spare, expected in ((0, 0), (5, 0), (6, 1), (17, 2), (29, 4), (47, 4)):
            self.promoted.clear()
            self.assertEqual(
                anchors.refresh(
                    self, self._rake_files, self.num_gpu_blocks - spare, promote, False
                ),
                [expected] * 2,
            )
            self.assertEqual(
                self.promoted,
                [(k, p * 9) for k in "AB" for p in (99, 76, 63, 31)[:expected]],
            )
        self.available.clear()
        self.assertEqual(
            anchors.refresh(self, self._rake_files, 200, promote, False), [0, 0]
        )

    def test_switch_policy_survives_numeric_arguments(self):
        params = {"vllm_xargs": {"rake_steps": 4, "rake_keep_two": 1}}
        with patch.object(switch_trial.probe, "request") as send:
            for policy in ("one", "two", "anchors", "spread", "during"):
                with switch_trial.use(policy):
                    switch_trial.probe.request(params=params)
                flags = send.call_args.kwargs["params"]["vllm_xargs"]
                self.assertEqual(flags["rake_steps"], 4)
                self.assertEqual(
                    flags.get("rake_anchors"),
                    {"anchors": "tail", "spread": "spread", "during": "during"}.get(
                        policy
                    ),
                )
                if policy == "one":
                    self.assertIs(type(flags["rake_keep_two"]), int)
                    self.assertEqual(flags["rake_keep_two"], 0)
                else:
                    self.assertNotIn("rake_keep_two", flags)
                self.assertIs(switch_trial.probe.request, send)
        self.assertEqual(params["vllm_xargs"]["rake_keep_two"], 1)
        self.assertTrue(
            {r["salt"] for r in switch_trial.schedule()}.isdisjoint(
                r["salt"] for r in switch_trial.schedule(rejected=True)
            )
        )

    def test_switch_trace_confirms_active_policy(self):
        def parse(text, policy):
            row = {
                "input_tokens": 32768,
                "reused": 0,
                "visit": 1,
                "document": "C",
                "case": "new",
                "policy": policy,
            }
            f = SimpleNamespace(read_text=lambda: text)
            return list(
                paths.parse(
                    f,
                    iter([row]),
                    "anchors" if policy == "anchors" else "trio",
                    self.assertTrue,
                )
            )

        saved = "saved 57 0 0 329\n"
        enabled = "busy 24 329 1\nboth 311 329 117\n"
        disabled = "busy 24 329 0\n"
        logs = enabled.replace("both ", "extra 3 2 3\nboth ")
        self.assertEqual(parse(logs + saved, "anchors")[0]["extra_old_max"], 2)
        for faulty in [
            enabled,
            logs.replace("extra 3", "extra 4"),
            logs.replace("extra 3 2", "extra 3 4"),
        ]:
            with self.assertRaises(AssertionError):
                parse(faulty + saved, "anchors")
        self.assertEqual(parse(enabled + saved, "two")[0]["moved_first"], 117)
        self.assertEqual(parse(disabled + saved, "one")[0]["priority_attempts"], 0)
        for log in (
            disabled + saved,
            saved,
            enabled + saved * 2,
            "busy 24 329 1\n" + saved,
        ):
            with self.assertRaises(AssertionError):
                parse(log, "two")
        with self.assertRaises(AssertionError):
            parse(enabled + saved, "one")

    def test_budget_for_three_logs(self):
        self.visited("A")
        self.visited("B")
        self.assertEqual(resident.budget(self._rake_files, 32768, 576), 302)
        self.assertGreater(resident.budget(self._rake_files, 65536, 576), 311)

    def test_whole_file_promotion_and_control(self):
        self.visited("A")
        self.visited("B")
        self.hash_block_size = 64

        def visit(request, capacity, enabled):
            self.num_gpu_blocks = capacity
            seen = []

            def attempt(pool, path):
                self.assertIs(pool, self)
                seen.append(path[0][0][0])
                return 0 if seen == ["A"] else len(path)

            request.sampling_params = SimpleNamespace(
                extra_args={"rake_keep_two": enabled}
            )
            with (
                patch.object(resident, "__package__", "observer"),
                patch.object(
                    resident,
                    "__spec__",
                    importlib.util.spec_from_file_location(
                        "observer.resident", resident.__file__
                    ),
                ),
                patch.dict(sys.modules, {"observer.revisits": revisits}),
            ):
                promoted = resident.promote_two(
                    self, request, self._rake_previous[1], 9, attempt
                )
            self.assertEqual(promoted, len(self._rake_previous[1]))
            return seen

        self.assertEqual(visit(self.key("C", 57), 302, True), ["A", "B"])
        self.assertEqual(visit(self.key("C", 57), 301, True), ["B"])
        self.assertEqual(visit(self.key("C", 57), 330, False), ["B"])
        for k in ("B", "A"):
            self.assertEqual(visit(self.key(k), 330, True), ["B"])
        self.visited("C", 57)
        self.assertEqual(visit(self.key("A"), 302, True), ["B", "C"])

    def test_no_state_no_anchor(self):
        self.visited("A")
        self.available.clear()
        revisits.save(self, self.key("A"), self._rake_previous, 576, 9)
        self.assertEqual(self._rake_files[0].partial, [])
        self.call("B")
        self.assertEqual(self.promoted, [(("A", 1026), 115)])


class FileEnd(unittest.TestCase):
    def setUp(self):
        self.hash_block_size = 64
        self.request = SimpleNamespace(
            request_id="r",
            shared_prefix_boundary=32512,
            num_prompt_tokens=32589,
            num_computed_tokens=32595,
            block_hashes=list(range(1, 510)),
            sampling_params=SimpleNamespace(extra_args={"rake_suffix": 31}),
        )
        self.b = SimpleNamespace(
            block_hash_num_tokens=32576, block_hash=509, ref_cnt=1, is_null=False
        )
        self.states = [
            SimpleNamespace(block_hash_num_tokens=32512, is_null=False)
            for _ in range(3)
        ]
        blocks = [None] * 56 + [self.b]
        self.attention = SimpleNamespace(
            block_size=576, req_to_blocks={"r": blocks}, kv_cache_group_id=0
        )
        self.pending = None
        self.added = False

    def get_cached_block(self, key, groups):
        self.assertEqual(key, 508)
        if groups == [0]:
            return [self.b] if self.added else None
        self.assertEqual(groups, [1, 2, 3])
        return self.states

    def is_block_unmaterialized(self, block):
        return block is self.pending

    def cache_partial_block(self, **args):
        self.assertIs(args["block"], self.b)
        self.assertIs(args["request"], self.request)
        self.assertEqual(args["num_tokens"], 32512)
        self.assertEqual(args["kv_cache_group_id"], 0)
        self.added = True
        return 508

    def run_index(self):
        return file_end.index_tail(
            self, self.request, self.attention, [1, 2, 3], lambda h: h
        )

    def test_shorter_key(self):
        self.assertTrue(self.run_index())
        self.assertFalse(self.run_index())
        self.assertEqual(self.b.block_hash, 509)
        self.assertEqual(self.b.block_hash_num_tokens, 32576)
        self.assertEqual(self.b.ref_cnt, 1)

    def test_declines(self):
        for obj, name, bad in [
            (self, "pending", self.b),
            (self, "pending", self.states[-1]),
            (self.b, "block_hash", 510),
            (self.b, "block_hash_num_tokens", 32512),
            (self.b, "block_hash_num_tokens", 33152),
            (self.b, "ref_cnt", 0),
            (self.states[1], "block_hash_num_tokens", 32576),
            (self.request, "num_computed_tokens", 32510),
            (self.request, "shared_prefix_boundary", 32448),
            (
                self.request.sampling_params,
                "extra_args",
                {"rake_suffix": 31, "rake_boundary": "state"},
            ),
            (self.request.sampling_params, "extra_args", {}),
            (self.request, "block_hashes", []),
        ]:
            with patch.object(obj, name, bad):
                self.assertFalse(self.run_index(), name)
        self.assertFalse(self.added)

    def test_grids(self):
        scheduler = SimpleNamespace(
            mamba_partial_cache_hit=True, block_size=576, hash_block_size=64
        )
        for mode, step in (("page", 576), ("state", 64), ("both", 64)):
            self.assertEqual(
                file_end.unit(scheduler, self.request, {"rake_boundary": mode}), step
            )
        scheduler.mamba_partial_cache_hit = False
        self.assertEqual(file_end.unit(scheduler, self.request, {}), 576)

    def test_filler_can_split_two_newlines(self):
        n = 32768
        limit = version_trial.length(n)

        def count(cfg, text):
            if text.endswith(version_trial.question("willow")):
                padding = text.count(" ok")
                # Two newlines share one ID only without padding.
                return limit - 24 + padding + bool(padding)
            return limit - 240

        # A minimal source is sufficient to put the marker before five jobs.
        base = "alpha" + "\nJob item\n" * 6
        with (
            patch.object(version_trial, "count", count),
            patch.object(version_trial, "document", return_value=("", {}, 6)),
            patch.object(
                version_trial, "source", return_value=(base, {"willow": "235672"})
            ),
        ):
            lines, padding, change, plans = version_trial.fit(None, n)
            self.assertEqual((lines, padding, change), (6, 23, limit - 240))
            self.assertEqual("".join(t[1] for t in plans), version_trial.ORDER)

    def test_offset_trials(self):
        import results

        rows = []
        for n in offset_trial.SIZES:
            plans = list(offset_trial.tasks(n, n // 36, 52))
            self.assertEqual(len(plans), 49)
            positions = sorted(
                x["offset"] // 4 for x, _, _, _ in plans if x["kind"] == "change"
            )
            self.assertEqual(positions, list(range(16)))
            tickets = [a for x, _, _, a in plans if x["label"] == "iris"]
            self.assertEqual(len(set(tickets)), 16)
            count = offset_trial.target(n)
            for record, doc, tail, expected in plans:
                self.assertIn(expected, doc)
                row = {
                    **record,
                    "correct": True,
                    "finish": "stop",
                    "reply": expected,
                    "position": count - 220,
                    "input_tokens": count + record["offset"],
                    "drafts": 4,
                    "reused": 0,
                    "expected": expected,
                    "sha256": results.digest(doc + tail),
                    "limit": 24,
                    "temperature": 0,
                    "seed": 751,
                    "visible_ms": 10,
                    "prefill_ms": 7,
                    "e2e_ms": 56,
                }
                rows.append(row)
        offset_stats.validate(rows, results.inputs, results.require)
        groups = {(name, "offsets"): rows for name in offset_trial.PROFILES}
        totals = list(
            offset_stats.summary(
                groups, results.matched, results.first, results.total, results.require
            )
        )
        self.assertEqual(
            [
                r["correct"]
                for r in totals
                if r["band"] == "all" and r["request"] == "follow"
            ],
            [96] * 3,
        )
        for field, value in (
            ("offset", -1),
            ("reused", rows[1]["position"] + 1),
            ("sha256", ""),
            ("correct", False),
        ):
            broken = [rows[0], {**rows[1], field: value}, *rows[2:]]
            with self.assertRaises((AssertionError, ValueError)):
                offset_stats.validate(broken, results.inputs, results.require)

    def test_replay_settings(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "replay"
            profile_builder.assemble(root, **profile_builder.PROFILES["replay"])
            launch = (root / "swift/launch.sh").read_text()
            for token in (
                '"num_speculative_tokens":4',
                "--use-replayssm",
                "--replayssm-buffer-len 32",
                "--mamba-backend triton",
            ):
                self.assertIn(token, launch)
            plugin = root / "swift/rake_swift"
            self.assertIn("PAGE = 768", (plugin / "staged.py").read_text())
            self.assertIn("RECENT_PAGES = 5", (plugin / "draft.py").read_text())
            manifests = json.loads(
                (profile_builder.HERE / "snapshots/manifests.json").read_text()
            )
            self.assertEqual(manifests["offset64"], manifests["edge"])
            self.assertEqual(manifests["offset32"], manifests["grain"])
            for name in ("replay-eight", "replay", *offset_trial.PROFILES):
                manifest = profile_builder.HERE / "data" / name / "manifest.txt"
                if manifest.exists():
                    self.assertEqual(
                        manifest.read_text().strip(), manifests[name] + "  SHA256SUMS"
                    )

    def test_fine_grid(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "grain"
            profile_builder.assemble(root, **profile_builder.PROFILES["grain"])
            plugin = root / "swift/rake_swift"
            self.assertIn(
                "--prefix-match-unit 32", (root / "swift/launch.sh").read_text()
            )
            self.assertIn("UNIT = 32", (plugin / "recent.py").read_text())
            self.assertIn("hash_unit == 32", (plugin / "refresh.py").read_text())
            spec = importlib.util.spec_from_file_location(
                "fine_end", plugin / "file_end.py"
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            model = SimpleNamespace(
                mamba_partial_cache_hit=True, block_size=576, hash_block_size=32
            )
            req = SimpleNamespace(num_prompt_tokens=65536)
            self.assertEqual(mod.unit(model, req, {}), 32)
            model.hash_block_size = 64
            self.assertEqual(mod.unit(model, req, {}), 576)
            self.assertEqual(file_end.unit(model, req, {}), 64)

    def test_byte_grid(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "edge8"
            profile_builder.assemble(root, **profile_builder.PROFILES["edge8"])
            spec = importlib.util.spec_from_file_location(
                "byte_end", root / "swift/rake_swift/file_end.py"
            )
            plugin = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(plugin)
            self.assertFalse(
                plugin.index_tail(
                    self, self.request, self.attention, [1, 2, 3], lambda value: value
                )
            )
            self.attention.block_size = 1152
            self.attention.req_to_blocks = {"r": [None] * 28 + [self.b]}
            self.assertTrue(
                plugin.index_tail(
                    self, self.request, self.attention, [1, 2, 3], lambda value: value
                )
            )
            self.assertEqual(self.b.block_hash, 509)
            self.assertEqual(self.b.ref_cnt, 1)
            self.assertEqual(self.b.block_hash_num_tokens, 32576)
            self.assertFalse(
                plugin.index_tail(
                    self, self.request, self.attention, [1, 2, 3], lambda value: value
                )
            )

    def test_end_design(self):
        schedule = list(end_trial.design())
        self.assertEqual(len(schedule), 12)
        self.assertEqual(sorted(r[3] for r in schedule if r[2]), list(range(9)))
        for order in itertools.permutations(end_trial.ARMS):
            self.assertEqual(sum(r[-1] == order for r in schedule), 2)
        for _, size, active, _, n, _ in schedule:
            self.assertEqual(n % 64, 12 if active else 48)
            self.assertLess(abs(size - n), 1024)


class Fragments(unittest.TestCase):
    function = 'def greet(user):\n    # user\n    return "user" + user'

    def test_literal_and_rename(self):
        edits = [["rename", "user", "name"], ["replace", '"user"', '"hello "']]
        want = 'def greet(name):\n    # user\n    return "hello " + name'
        for msg in [json.dumps(edits), "```json\n" + json.dumps(edits[::-1]) + "\n```"]:
            self.assertEqual(fragments.reconstruct(self.function, msg, "stop"), want)

    def test_reject(self):
        for operations in (
            [],
            {},
            [["rename", "user", "return"]],
            [["replace", "", "ok"]],
            [["replace", "missing", "abc"]],
            [["replace", "greet", "demo"]],
            [["replace", "user", ""]],
            [["replace", "user", "user"]],
            [["replace", "return", "pass"], ["replace", "turn", "s"]],
            [["replace", "user", "x"], ["rename", "user", "y"]],
            [["replace", "user", "z" * 5000]],
            [["replace", "user", 1]],
            [["run", "a", "b"]],
        ):
            with self.assertRaises(ValueError):
                fragments.reconstruct(self.function, json.dumps(operations), "stop")
        with self.assertRaises(ValueError):
            fragments.reconstruct(self.function, '[["rename","user","name"]]', "length")

    def test_design(self):
        files = source_trials.collect()
        previous = {row[1].rsplit("\n\n", 1)[0].strip() for row in patches.tasks()}
        for group in ("examples", "transfer"):
            source = {r[1].strip() for r in output_trial.tasks(group)}
            self.assertEqual(len(source), 24)
            self.assertFalse(previous & source)
            previous.update(source)
            rows = list(output_trial.plan(group, files))
            self.assertEqual(len(rows), 98)
            for i in range(24):
                pair = rows[1 + 2 * i : 3 + 2 * i]
                other = rows[50 + 2 * i : 52 + 2 * i]
                self.assertEqual({r[3] for r in pair}, set(output_trial.MODES))
                self.assertEqual(pair[0][3], other[1][3])
                self.assertEqual(pair[0][6:], pair[1][6:])
                self.assertEqual(pair[0][6:], other[0][6:])
                for row in pair:
                    self.assertEqual([m["role"] for m in row[4]], ["user", "user"])
                    self.assertTrue(row[4][1]["content"].startswith(row[6].strip("\n")))
                    target.function_only(row[6], row[7], "stop")


class Reload(unittest.TestCase):
    def test_replacement(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "notes.txt"
            p.write_text("before")
            c = FileSession(p, chat=True)
            old = c.messages("first")
            c.commit(old, "one")
            self.assertIn("unchanged", c.reload_file())
            for bad in (b"", b"  \n", b"\xff"):
                p.write_bytes(bad)
                self.assertIn("Could not", c.reload_file())
                self.assertEqual(len(c.history), 2)
                self.assertEqual(c.prefix, "before\n\n")
            p.unlink()
            self.assertIn("Could not", c.reload_file())
            p.write_text("after")
            self.assertIn("reloaded", c.reload_file())
            self.assertEqual(c.history, [])
            self.assertEqual(c.messages("second")[0]["content"], "after\n\nsecond")
            self.assertEqual(old[0]["content"], "before\n\nfirst")

    def test_no_file(self):
        s = FileSession(chat=True)
        self.assertNotIn(":reload", s.introduction())
        self.assertIn("--context", s.reload_file())

    def test_independent(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x"
            p.write_text("text")
            s = FileSession(p)
            s.commit(s.messages("one"), "reply")
            self.assertFalse(s.history)
            p.write_text("new")
            self.assertEqual(s.reload_file(), "Document reloaded.")
            self.assertEqual(s.messages("two")[0]["content"], "new\n\ntwo")


class SourceProposals(unittest.TestCase):
    def test_two_paths_match_before_and_after_each_edit(self):
        args = capture.arguments("fallback", "steady13")
        self.assertEqual(
            (args[0].name, args[1]), ("span_trial.py", ["--thirteen", "--keep-file"])
        )
        item = {
            "case": "edit",
            "size": 65536,
            "slot": 1,
            "phase": "edit",
            "mode": "source",
            "keep_file": 1,
            "input_tokens": 64772,
            "reused": 64576,
            "tail_tokens": 180,
        }
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "states.check").write_text("1 64772 64576 64576 3 112 112 4\n")
            log = root / "paths.check"

            def audit():
                return list(span_stats.active_files("steady13", root, [item]))

            log.write_text("64772 64576 64576 2 232\n")
            self.assertEqual(audit()[0]["active"], 2)
            for line in [
                "64771 64576 64576 2 232",
                "64772 64576 65728 2 232",
                "64772 64576 64576 0 232",
                "64772 64576 64576 3 232",
            ]:
                log.write_text(line + "\n")
                with self.assertRaises(ValueError):
                    audit()
            log.write_text("")
            with self.assertRaises(ValueError):
                audit()

    def test_mtp_hint_ranking(self):
        for points in range(0, 39, 2):
            ordinary = weak_match.rank_score(points, 26, 37, 64)
            matched = weak_match.rank_score(points, 37, 37, 64)
            if points < 14:
                self.assertEqual(ordinary, 0)
                self.assertEqual(matched, points + 1)
                self.assertLess(matched, 14)
            else:
                self.assertEqual((ordinary, matched), (points, points))
            for unusable in (-1, 64):
                self.assertEqual(
                    weak_match.rank_score(points, 26, unusable, 64), points
                )

    def test_mtp_hint_scope(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("backoff", "span13"):
                root = Path(d) / name
                profile_builder.assemble(
                    root, **profile_builder.PROFILES[name], use_hint=True
                )
                src = root / "swift/rake_swift"
                scan = (src / "rake_align.py").read_text()
                hook = (src / "source_proposals.py").read_text()
                self.assertEqual(scan.count("hint.stride(0)"), 2)
                self.assertIn("points < 14", scan)
                self.assertIn("rake_hint=guess", hook)
                self.assertIn("verify.use_block_verification", hook)
                compile(scan, "rake_align.py", "exec")
                compile(hook, "source_proposals.py", "exec")

    def test_opening_schedule(self):
        cases = begin_cases.cases()
        earlier = list(edit_cases.cases())
        self.assertEqual(len({t["source"] for t in cases + earlier}), 36)
        self.assertEqual(
            hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
            "be7bf0972e5888ee1809a5ffc9eb551d649a9d2713eff93a90605df126af0d77",
        )
        self.assertEqual(
            len(begin_stats.render_checks(profile_builder.HERE / "data")), 114
        )
        for group in (cases, earlier):
            for n in begin_trial.SIZES:
                rows = list(begin_trial.schedule(group, n))
                self.assertEqual(len(rows), 2 * len(group) + 2)
                for mode in begin_trial.MODES:
                    for turn, slot in itertools.product((0, 1), repeat=2):
                        self.assertEqual(
                            sum(
                                (order, index, arm) == (turn, slot, mode)
                                for _, order, index, arm in rows[2:]
                            ),
                            len(group) // 4,
                        )
                for a, b in zip(rows[2::2], rows[3::2], strict=True):
                    self.assertEqual(a[0], b[0])
                    self.assertNotEqual(a[2], b[2])
                    self.assertNotEqual(a[3], b[3])

    def test_width_comparison_keeps_matched_pairs_separate(self):
        point = {
            "size": 65536,
            "case": "unseen_change",
            "turn": 0,
            "slot": 0,
            "mode": "source",
            "project_sha256": "project",
            "source_sha256": "snippet",
            "instruction": "Use the new option",
            "group": "editor",
            "input": 65502,
            "reply": "def f(): return 1",
            "finish": "stop",
            "output": 6,
            "correct": 1,
            "reused": 65152,
            "command_s": 0.71,
            "first_text_ms": 104,
        }

        def compare(**changes):
            return next(edit_stats.width_changes([point], [{**point, **changes}]))

        self.assertEqual(compare(command_s=0.55)["matched"], 1)
        self.assertEqual(compare(output=5)["matched"], 0)
        self.assertEqual(compare(reused=65088)["matched"], 0)
        self.assertEqual(compare(finish="length")["same_reply"], 0)
        self.assertEqual(compare(reply="x")["matched"], 0)
        with self.assertRaises(ValueError):
            compare(input=65499)

    def test_session_schedule(self):
        cases = list(edit_cases.cases())
        schedules = []
        for block in (0, 1):
            planned = list(
                edit_session.schedule(try_edit.SIZES, try_edit.PRIME, cases, block)
            )
            self.assertEqual(len(planned), 39)
            edits = [(n, t["id"]) for n, t in planned if t is not try_edit.PRIME]
            self.assertEqual(len(set(edits)), 36)
            schedules.append(edits)
            for mode in edit_session.MODES:
                rows = [
                    (n, t)
                    for n, tasks in edit_stats.designs(cases, (block, mode))
                    for t, _, _, _ in tasks
                ]
                self.assertEqual(planned, rows)
        self.assertEqual(schedules[0], schedules[1][::-1])

    def test_thirteen_slot_schedule(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "span13"
            profile_builder.assemble(root, **profile_builder.PROFILES["span13"])
            start = (root / "swift/launch.sh").read_text()
            config = json.loads(start.split("spec='", 1)[1].split("'", 1)[0])
            worker = root / "swift/rake_swift"
            state = runpy.run_path(str(worker / "window.py"))
            self.assertEqual(config["num_speculative_tokens"], 13)
            self.assertEqual(
                config["num_speculative_tokens_per_batch_size"], state["LONG"]
            )
            self.assertEqual(state["LOOKUP"][13], [0, 13, 7, 6, 4, 3, 2])
            for p in worker.glob("*.py"):
                ast.parse(p.read_text(), filename=str(p))
        files = source_trials.collect()
        for n in span_trial.SIZES:
            short = span_trial.configured(n, files, 7)
            long = span_trial.configured(n, files, 13)
            for a, b in zip(short, long, strict=True):
                self.assertEqual(a[:-1], b[:-1])
                self.assertEqual(a[-1][:-1], b[-1][:-1])
                self.assertEqual(b[-1][-1], 13 if b[3] == "source" else a[-1][-1])

    def test_same_edit_required_across_launches(self):
        folder = Path(__file__).resolve().parent / "data" / "backoff"
        sample = next(
            r for r in span_stats.load_fallback(folder) if r["phase"] == "edit"
        )

        def replay(**change):
            groups = {
                ("backoff", "fallback"): [sample],
                ("hint7", "fallback"): [{**sample, **change}],
            }
            return next(
                span_stats.matched_rounds(groups, lambda xs: 1, lambda row: True)
            )

        self.assertEqual(replay()["matched"], 1)
        for change in (
            {"reply": "changed"},
            {"reused": -1},
            {"generated": -1},
            {"finish": "changed"},
        ):
            self.assertEqual(replay(**change)["matched"], 0)
        with self.assertRaises(ValueError):
            replay(sha256="changed")

    def test_verified_width_change(self):
        path = Path(__file__).resolve().parent / "data" / "backoff"
        rows = span_stats.load_fallback(path)
        mixed = [
            x for x in span_stats.switches(path.name, path, rows) if x["neural_calls"]
        ]
        self.assertEqual(len(mixed), 12)
        calls = next(x for x in mixed if x["case"].endswith("06-encode"))
        self.assertEqual(calls["proposals"], 14 * 7 + (131 - 14) * 6)
        wrong = next(r for r in rows if r["case"] == calls["case"])["counts"]
        wrong["verified_tokens_per_pos_6"] -= 1
        with (
            patch.object(span_stats, "read", return_value=rows),
            self.assertRaises(ValueError),
        ):
            span_stats.load_fallback(path)
        wrong["verified_tokens_per_pos_6"] += 1
        wrong["draft_tokens"] = wrong["verified_tokens"] = 131 * 7
        with (
            patch.object(span_stats, "read", return_value=rows),
            self.assertRaises(ValueError),
        ):
            span_stats.load_fallback(path)

    def test_backoff(self):
        def fresh():
            return SimpleNamespace(
                num_output_tokens=0,
                num_prompt_tokens=65536,
                sampling_params=SimpleNamespace(
                    temperature=0, extra_args={"rake_proposal": "source"}
                ),
            )

        request = fresh()
        for width in [6, 4, 8, 7.0]:
            self.assertEqual(backoff.choose(request, width), width)
            self.assertFalse(hasattr(request, "_rake_progress"))
        self.assertEqual(backoff.choose(request, 7), 7)
        for n in range(1, 25, 2):
            request.num_output_tokens = n
            self.assertEqual(backoff.choose(request, 7), 7)
            self.assertEqual(backoff.choose(request, 7), 7)
        request.num_output_tokens = 25
        self.assertEqual(backoff.choose(request, 7), 6)
        request.num_output_tokens += 6
        self.assertEqual(backoff.choose(request, 7), 6)
        self.assertEqual(backoff.choose(fresh(), 7), 7)
        other = fresh()
        for n in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, *range(1, 121, 4)]:
            other.num_output_tokens = n
            self.assertEqual(backoff.choose(other, 7), 7)
        for limit, token, temperature, quick in [
            (16383, "source", 0, False),
            (67585, "source", 0, False),
            (32768, "neural", 0, False),
            (32768, "source", 0.7, False),
            (32768, "source", 0, True),
        ]:
            candidate = fresh()
            candidate.num_prompt_tokens = limit
            candidate.sampling_params.temperature = temperature
            candidate.sampling_params.extra_args = {
                "rake_proposal": token,
                "rake_quick": quick,
            }
            self.assertEqual(backoff.choose(candidate, 7), 7)
            self.assertFalse(hasattr(candidate, "_rake_progress"))

    def test_opt_in(self):
        flags = {"rake_proposal": "source", "rake_steps": 6}
        params = SimpleNamespace(
            extra_args=flags,
            temperature=0,
            n=1,
            top_p=1,
            top_k=-1,
            min_p=0,
            presence_penalty=0,
            frequency_penalty=0,
            repetition_penalty=1,
            logprobs=None,
            prompt_logprobs=None,
            structured_outputs=None,
            watermarking=False,
            allowed_token_ids=None,
            bad_words=None,
            logit_bias=None,
        )
        req = SimpleNamespace(prompt_len=65536, mm_features=[], sampling_params=params)
        self.assertTrue(source_proposals.eligible(req))
        for obj, attr, value in [
            (req, "prompt_len", 128),
            (req, "prompt_len", 70000),
            (req, "mm_features", [1]),
            (params, "temperature", 0.7),
            (params, "n", 2),
            (params, "extra_args", None),
            (params, "logprobs", 0),
            (params, "structured_outputs", {}),
            (params, "frequency_penalty", 1),
            (params, "extra_args", {**flags, "rake_quick": 1}),
            (params, "extra_args", {**flags, "rake_steps": 8}),
            (params, "extra_args", {**flags, "rake_proposal": "neural"}),
        ]:
            with patch.object(obj, attr, value):
                self.assertFalse(source_proposals.eligible(req), attr)

    def test_slot_reuse(self):
        route = source_proposals.Route("active", 6)
        batch = SimpleNamespace(req_ids=["active"], idx_mapping_np=[2], num_reqs=1)
        opts = {"num_speculative_tokens": 6}

        def selected(**extra):
            return source_proposals.route_for({2: route}, batch, {**opts, **extra})

        self.assertIs(selected(), route)
        self.assertIsNone(selected(num_speculative_tokens=0))
        self.assertIsNone(selected(num_speculative_tokens=7))
        self.assertIsNone(selected(dummy_run=True))
        self.assertIsNone(selected(is_profile=True))
        for field, bad in (
            ("num_reqs", 2),
            ("req_ids", ["different"]),
            ("idx_mapping_np", [1]),
        ):
            with patch.object(batch, field, bad):
                self.assertIsNone(selected())

    def test_balance(self):
        files = source_trials.collect()
        for n in span_trial.SIZES:
            events = list(span_trial.tasks(n, files))
            self.assertEqual(len(events), 54)
            group = [
                (order, slot, mode)
                for phase, order, slot, mode, _ in events
                if phase == "edit"
            ]
            for condition in itertools.product((0, 1), (0, 1), ("neural", "source")):
                self.assertEqual(group.count(condition), 6)
            for a, b in zip(events[4:52:2], events[5:52:2], strict=True):
                self.assertNotEqual(a[2], b[2])
                self.assertNotEqual(a[3], b[3])
                self.assertEqual(a[4], b[4])


class Workloads(unittest.TestCase):
    def test_target(self):
        body = "def f(x): return x"
        doc = "prior code\n\n"
        plain, q = target.arrange(doc, body, "plain")
        distinct, other = target.arrange(doc, body, "separate")
        self.assertEqual(q, other)
        self.assertEqual(plain, [{"role": "user", "content": doc + body}])
        self.assertEqual([m["content"] for m in distinct], [doc, body])
        self.assertEqual({t["role"] for t in distinct}, {"user"})
        annotated, _ = target.arrange(doc, body, "both")
        self.assertIn("function f ", annotated[-1]["content"])
        with self.assertRaises(ValueError):
            target.arrange(doc, body, "invalid")

    def test_bare_function(self):
        source = "def f():\n    return 1"
        changed = "def f():\n    return 2"
        for ending in ("", "py", "python"):
            wrapped = f"```{ending}\n{changed}\n```"
            self.assertEqual(target.function_only(source, wrapped, "stop"), changed)
        self.assertEqual(target.function_only(source, changed, "stop"), changed)
        for error in (
            "def other(): pass",
            "def f(",
            "import os\n" + changed,
            changed + "\n" + source,
            "```python\n" + changed,
            "words\n```py\n" + changed + "\n```",
            "",
        ):
            with self.subTest(answer=error), self.assertRaises(ValueError):
                target.function_only(source, error, "stop")
        with self.assertRaises(ValueError):
            target.function_only(source, changed, "length")

    def test_second_pack(self):
        first = {row[1] for row in patches.tasks()}
        second = {row[1] for row in boundary.second()}
        self.assertEqual(len(first), 24)
        self.assertEqual(len(second), 24)
        self.assertFalse(first & second)
        files = source_trials.collect()
        for suite, expected in (("pilot", 24), ("follow", 18), ("second", 96)):
            rows = list(boundary.cases(suite, files))
            self.assertEqual(len(rows), expected)
            self.assertEqual(
                len({(n, k, mode) for n, _, k, mode, *_ in rows}), expected
            )

    def test_balanced_functions(self):
        files = source_trials.collect()
        for size in choice.EDIT_SIZES:
            first, *rows = choice.edits(size, files)
            self.assertEqual(first[0], "load")
            self.assertEqual(len(rows), 96)
            transitions = {}
            for i in range(0, len(rows), 4):
                chunk = rows[i : i + 4]
                self.assertTrue(all(r[1:7] == chunk[0][1:7] for r in chunk))
                for pair in itertools.pairwise(x[-1] for x in chunk):
                    transitions[pair] = transitions.get(pair, 0) + 1
                self.assertEqual(sorted(x[-1] for x in chunk), list(choice.WIDTHS))
            self.assertEqual(
                transitions, dict.fromkeys(itertools.permutations(choice.WIDTHS, 2), 6)
            )

    def test_paired(self):
        self.assertEqual(paired.resample([1, 0], [2, 1], seed=5), (50, 50, 50))
        self.assertEqual(
            paired.resample([2, 4], [1, 2], seed=0, percentage=True), (50, 50, 50)
        )

    def test_writing_order(self):
        for size in choice.confirm.SIZES:
            _, keys = source("test", 100)
            a, b = [
                list(choice.writing(size, "context", keys, reverse=order))
                for order in (False, True)
            ]
            self.assertEqual(a[:3], b[:3])
            self.assertEqual(len(a), 27)
            for i in range(3, 27, 2):
                self.assertEqual(a[i : i + 2], b[i : i + 2][::-1])
                self.assertEqual(a[i][:-1], a[i + 1][:-1])

    def test_recorded_worker_packages(self):
        src = profile_builder.HERE / "snapshots/manifests.json"
        records = json.loads(src.read_text())
        self.assertTrue(
            {"draft", "tail", "split", "edge", "edge8", "trio", "anchors", "spread"}
            <= records.keys()
        )
        with tempfile.TemporaryDirectory() as d:
            for name, expected in records.items():
                path = Path(d) / name
                profile_builder.assemble(
                    path, recorded=name, **profile_builder.PROFILES[name]
                )
                self.assertEqual(
                    hashlib.sha256((path / "SHA256SUMS").read_bytes()).hexdigest(),
                    expected,
                )
            dest = Path(d) / "no-worker"
            with self.assertRaises(ValueError):
                profile_builder.assemble(dest, recorded="focus")
            self.assertFalse(dest.exists())

    def test_four_draft_server(self):
        self.assertEqual(capture.plan("trio", True), ("switches",))
        self.assertEqual(capture.plan("anchors"), ("projects",))
        self.assertEqual(
            capture.arguments("projects", "isolated")[1], ["--anchors", "--reverse"]
        )
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "trial"
            profile_builder.assemble(root, **profile_builder.PROFILES["trio"])
            launch = (root / "swift/launch.sh").read_text()
            self.assertIn("--max-num-seqs 4 ", launch)
            config = json.loads(
                next(
                    line for line in launch.splitlines() if line.startswith("spec=")
                ).split("'", 2)[1]
            )
            self.assertEqual(config["num_speculative_tokens"], 4)
            self.assertEqual(
                config["num_speculative_tokens_per_batch_size"],
                [[1, 1, 4], [2, 2, 3], [3, 4, 2]],
            )
            self.assertIn(
                "if len(boundaries) == 1:",
                (root / "swift/rake_swift/recent.py").read_text(),
            )
            self.assertIn(
                "3 * 6 + 1", (root / "swift/rake_swift/resident.py").read_text()
            )

    def test_capture(self):
        for arm in ("copies", "copies8", "edge", "edge8"):
            self.assertEqual(capture.plan(arm, True), ("confirm", "practice"))
            self.assertTrue(profile_builder.PROFILES[arm]["coalesce"])
        self.assertNotIn("pilot", capture.plan("reference", True))
        self.assertIn("second", capture.plan("aligned", True))
        self.assertEqual(
            capture.plan("recent", True),
            ("writing", "functions", "examples", "transfer", "recall", "reverse"),
        )
        for key, mode in (("writing", "writing"), ("functions", "edits")):
            script, flags = capture.arguments(key, "recent")
            self.assertEqual((script.name, flags), ("choice.py", [mode]))
        for k in ("examples", "transfer"):
            script, flags = capture.arguments(k, "recent")
            self.assertEqual((script.name, flags), ("output_trial.py", [k]))
        for name in capture.RUNS:
            self.assertIn(name, profile_builder.PROFILES)
            for task in capture.plan(name):
                script, flags = capture.arguments(task, name)
                self.assertTrue(script.is_file(), task)
                self.assertIsInstance(flags, list)

    def test_recall(self):
        runs = list(recall.cases())
        self.assertEqual(len(runs), 132)
        for i in range(0, 132, 33):
            group = runs[i : i + 33]
            self.assertEqual(len({r[-1] for r in group}), 17)
            self.assertEqual(sum(r[4] == "plain" for r in group[1::2]), 8)
            for a, b in zip(group[1::2], group[2::2], strict=True):
                self.assertEqual(a[:4], b[:4])
                self.assertNotEqual(a[4], b[4])
                self.assertEqual(a[6:], b[6:])
                texts = ["".join(m["content"] for m in r[5]) for r in [a, b]]
                self.assertEqual(texts[0], texts[1])
                self.assertIn(a[-1], texts[0])

    def test_edits(self):
        text, _ = source("R84537-65536", 2260)
        cases = list(edits.revisions(text))
        self.assertEqual(len(cases), 13)
        for _, updated, _, expected, n in cases[1:]:
            self.assertEqual(text[:n], updated[:n])
            self.assertEqual(updated.count(expected), 1)
            self.assertLess(n, len(text))

    def test_python(self):
        sources = source_trials.collect()
        self.assertEqual(len(list(patches.tasks())), 24)
        for size in source_trials.SIZES:
            tasks = list(source_trials.cases(size, sources))
            self.assertEqual(len(tasks), 9)
            for before, edit, restore in zip(
                tasks[::3], tasks[1::3], tasks[2::3], strict=True
            ):
                self.assertEqual(before[2:], restore[2:])
                n = before[-1]
                expect = before[2][:n] + edit[4] + before[2][n + len(before[4]) :]
                self.assertEqual(edit[2], expect)


class FilePriority(unittest.TestCase):
    def test_active_files(self):
        empty = set()

        def ready(key, groups):
            return [] if key in empty else [object()]

        pool = SimpleNamespace(hash_block_size=64, get_cached_block=ready)

        def ask(end):
            return active_files.existing(pool, list(range(4096)), end, [0], [1, 2, 3])

        path = ask(2 * 576 + 64)
        self.assertEqual([r[0] for r in path.path], [8, 17, 18, 18])
        self.assertEqual(path.identity, 8)
        self.assertIsNone(ask(2 * 576 + 65))
        empty.add(18)
        alt = ask(2 * 576 + 64)
        self.assertEqual(alt.point, 2 * 576)
        self.assertEqual([r[0] for r in alt.path], [8, 17, 17])
        self.assertEqual(active_files.finish(pool, path, lambda p, t: 0), (0, 0))

        def visit(p, t):
            self.assertIs(p, pool)
            return len(t)

        for k in range(3):
            entry = active_files.Entry(k, alt.point, alt.path)
            count, moved = active_files.finish(pool, entry, visit)
            self.assertEqual(count, min(2, k + 1))
            self.assertEqual(moved, 3 * count)
        self.assertEqual([x.identity for x in pool._rake_attachments], [1, 2])
        active_files.finish(pool, None, lambda p, t: 0)
        self.assertEqual(pool._rake_attachments, ())

    def test_root_schedule(self):
        for repeat in (True, False):
            schedule = root_trial.design(49152, repeat)
            prior = None
            values = []
            for _ in range(68):
                _, _, _, _, _, meta = schedule.send(prior)
                values.append((meta["order"], meta["keep"], meta["salt"]))
                prior = {"reply": "A placeholder."}
            self.assertIsNone(next(schedule, None))
            self.assertEqual(len({v[2] for v in values}), 4)
            self.assertTrue(all(k == (o ^ int(repeat)) for o, k, _ in values))

    def test_priority_receipts(self):
        rows = []
        audits = []
        files = []
        seq = root_trial.design(49152)
        prev = None
        for _ in range(68):
            case, turns, hint, expected, limit, fields = seq.send(prev)
            mark = 49088 if hint else 0
            hit = 0 if fields["kind"] == "load" else 49088
            if hint:
                fields["tail_tokens"] = 64
                flag = fields["keep"]
                pages = (mark - 1) // 576
                audits.append(f"{flag} 49152 {mark} {hit} 3 {pages} {pages} 0")
            if fields["keep"]:
                files.append(f"49152 {mark} {mark} 1 89")
            prev = {
                **fields,
                "case": case,
                "seed": 731,
                "limit": limit,
                "sha256": hashlib.sha256(
                    json.dumps(turns, ensure_ascii=False).encode()
                ).hexdigest(),
                "drafts": 4,
                "temperature": 0,
                "input_tokens": 49152,
                "reused": hit,
                "expected": expected,
                "reply": expected or "Uniform text.",
                "finish": "stop",
                "generated": 4,
                "correct": 1 if expected else None,
            }
            rows.append(prev)
        root_trial.validate(rows, self.assertTrue)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            digest = hashlib.sha256(Path(root_trial.__file__).read_bytes()).hexdigest()
            (folder / "root49.check").write_text(f"{digest}  ../probe/root_trial.py\n")
            (folder / "root49.before").write_text("\n".join(audits))
            after = folder / "root49.after"
            after.write_text("\n".join(files))
            merged = list(root_stats.read(folder, "root49", rows))
            paired = list(
                root_stats.pairs("root49", merged, lambda _: 120, lambda _: 1)
            )
            for section in root_stats.summary(paired):
                self.assertEqual(
                    (section["total_s"], section["same_ticket"], section["correct"]),
                    (34, 16, 16),
                )
            after.write_text("\n".join(files + files[:1]))
            with self.assertRaises(ValueError):
                list(root_stats.read(folder, "root49", rows))

    def test_document_hint(self):
        flags = {"rake_keep_file": 1, "rake_suffix": 257}
        req = SimpleNamespace(
            sampling_params=SimpleNamespace(extra_args=flags),
            num_prompt_tokens=65021,
            block_hashes=list(range(1024)),
        )
        self.assertEqual(protect_file.boundary(req), (1, 64704))
        flags["rake_keep_file"] = 0
        self.assertEqual(protect_file.boundary(req), (0, 64704))
        for value in (2, True, "0", None):
            flags["rake_keep_file"] = value
            self.assertIsNone(protect_file.boundary(req))
        flags["rake_keep_file"] = 1
        for value in (0, 1.2, "123", True, 60000):
            flags["rake_suffix"] = value
            self.assertIsNone(protect_file.boundary(req))

    def test_requires_whole_path(self):
        attention, states = [0], [1, 2, 3]
        point = 64640
        req = SimpleNamespace(block_hashes=list(range(1024)))
        key = point // 64 - 1
        absent = set()

        def present(h, groups):
            return (
                None
                if (h, groups[0]) in absent
                else [SimpleNamespace(is_null=False, group=x) for x in groups]
            )

        pool = SimpleNamespace(
            get_cached_block=present, is_block_unmaterialized=lambda block: False
        )
        passed = []

        def promote(pool, path):
            passed.append(path)
            return 4

        def audit(switch=1, hit=64960):
            return protect_file.assess(
                pool, req, (attention, states), point, hit, switch, promote
            )

        self.assertEqual(audit(0), (3, 112, 112, 0))
        self.assertEqual(audit(hit=64512), (3, 112, 112, 0))
        self.assertEqual(audit(), (3, 112, 112, 4))
        absent.add((key, 1))
        self.assertEqual(audit(), (1, 112, 112, 0))
        absent.clear()
        absent.add((key, 0))
        self.assertEqual(audit(), (2, 112, 112, 0))
        absent.clear()
        absent.add((8, 0))
        self.assertEqual(audit(), (3, 112, 111, 0))
        self.assertEqual(passed, [[(key, attention), (key, states)]])

    def test_pair_order(self):
        cases = begin_cases.cases()
        for repeat in (True, False):
            schedule = list(protect_trial.tasks(cases, repeat))
            self.assertEqual(len(schedule), 52 if repeat else 156)
            arms = [[r for r in schedule if r[2] == flag] for flag in (0, 1)]
            for a, b in zip(*arms, strict=True):
                self.assertEqual((a[0], a[3:]), (b[0], b[3:]))
                self.assertNotEqual(a[1], b[1])
                self.assertNotEqual(
                    protect_trial.tag(a[0], 0, a[3], repeat),
                    protect_trial.tag(a[0], 1, a[3], repeat),
                )
                if a[4] == "copy":
                    self.assertEqual(a[-1]["source"], a[-1]["expected"])
                elif a[4] != "open":
                    self.assertNotEqual(a[-1]["source"], a[-1]["expected"])
        with self.assertRaises(ValueError):
            list(protect_trial.tasks(cases[:-1]))


class ReplyOpening(unittest.TestCase):
    def test_cache_switch(self):
        cases = begin_cases.cases()
        for n in begin_trial.SIZES:
            items = list(name_trial.schedule(cases, n))[2:]
            for mode in ("whole", "blocks"):
                cells = [(slot, order) for _, order, slot, key in items if mode == key]
                self.assertEqual(
                    [cells.count((slot, t)) for slot in range(2) for t in range(2)],
                    [6] * 4,
                )
        whole, blocks = [
            name_trial.command("worker", "test.py", "cache", "task", mode)
            for mode in ("whole", "blocks")
        ]
        self.assertIn("--begin-function", blocks)
        self.assertEqual(whole, blocks + ["--no-text-cache"])

    def test_next_token_receipts(self):
        folder = name_stats.HERE / "data"
        choice = list(name_stats.diagnostics(folder, "choice"))
        split = list(name_stats.diagnostics(folder, "split"))
        self.assertEqual(len(choice), 24)
        self.assertEqual([r["case"] for r in choice], [r["case"] for r in split])
        self.assertEqual(sum(r["paren_newline"] for r in choice), 23)
        for x, y in zip(choice, split, strict=True):
            self.assertTrue(x["name_same_start"] and x["paren_same_start"])
            self.assertTrue(x["name_expected"])
            self.assertTrue(y["name_expected"] and y["paren_expected"])
            self.assertTrue(y["equal_next"])

    def test_newline_after_parenthesis(self):
        rows = list(name_stats.compared(name_stats.HERE / "data", "name"))
        self.assertEqual(len(rows), 72)
        self.assertEqual(sum(x["paren_newline"] for x in rows), 66)
        self.assertEqual(sum(x["paren_has_piece"] for x in rows), 0)
        self.assertEqual(sum(x["name_has_piece"] for x in rows), 72)
        self.assertTrue(all(x["same_control"] for x in rows))

    def test_six_starts(self):
        cases = list(edit_cases.cases())
        issued = list(frame_trial.plan(cases))
        self.assertEqual(len(issued), 72)
        for mode in frame_trial.MODES:
            rows = [r for r in issued if r[1] == mode]
            self.assertEqual([r[0] for r in rows], cases)
            self.assertEqual(sorted(r[2] for r in rows), sorted(list(range(6)) * 2))
            self.assertEqual(sorted(r[3] for r in rows), [0] * 6 + [1] * 6)
        with self.assertRaises(ValueError):
            list(frame_trial.plan(cases[:-1]))
        with self.assertRaises(ValueError):
            frame_trial.script("unrelated command")

    def test_review_counts_lines_without_reference(self):
        compare = begin_stats.footprint
        original = "def f():\n    return 1"
        self.assertEqual(compare(original, original), "unchanged")
        self.assertEqual(compare(original, original + "0"), "one")
        self.assertEqual(compare(original, original + "\n"), "other")
        self.assertEqual(compare(original, "def g():\n    return 2"), "other")
        self.assertEqual(compare(original, "def f():\n    return  1"), "one")

    def test_format_is_a_separate_outcome(self):
        expected = "def f(a):\n    return a"

        def test(reply, stop="stop"):
            return frame_stats.score(
                {"case": "demo", "reply": reply, "finish": stop}, expected
            )

        self.assertEqual(test(expected), (1, 1))
        self.assertEqual(test(expected, "length"), (0, 0))
        self.assertEqual(test("def f(\n    a,\n):\n    return a"), (0, 1))
        self.assertEqual(test("def f(a):\n    return 4"), (0, 0))
        self.assertEqual(test("def f("), (0, 0))


class PairedChat(unittest.TestCase):
    def test_repeated_files(self):
        old = pair_large.files(0)
        new = pair_repeat.files(0)
        self.assertEqual(len({s[:576] for d in (old, new) for s, _ in d.values()}), 4)
        for a, b in zip(pair_large.plan(0), pair_repeat.plan(0), strict=True):
            self.assertEqual(a[:-1], b[:-1])
            if a[2] != "write":
                self.assertIn(b[-1], new[a[0]][0])
            else:
                self.assertIsNone(b[-1])

    def test_same_order_with_two_large_files(self):
        ref = pair_large.pair_long
        docs = pair_large.files(0)
        self.assertEqual(docs["B"], ref.files(0)[65536])
        self.assertNotEqual(docs["A"][0][:576], docs["B"][0][:576])
        self.assertEqual(len(list(pair_large.plan(0))), 34)
        for mixed, high in zip(ref.plan(0), pair_large.plan(0), strict=True):
            self.assertEqual(mixed[1:5], high[1:5])
            self.assertEqual(mixed[0] == 65536, high[0] == "B")
            if high[0] == "B":
                self.assertEqual(mixed[-1], high[-1])
            if high[2] != "write":
                self.assertIn(high[-1], docs[high[0]][0])

    def test_different_files(self):
        documents = set()
        for block in (0, 1):
            docs = pair_trial.files(block)
            self.assertEqual(len(docs), 2)
            for doc, _ in docs.values():
                documents.add(doc[:576])
            rows = list(pair_trial.plan(block))
            self.assertEqual(len(rows), 26)
            self.assertEqual(sum(item[3] for item in rows), 8)
            for size, step, kind, reset, prompt, answer in rows:
                self.assertNotIn("\n", prompt)
                self.assertEqual(answer is None, kind == "write")
                if answer is not None:
                    self.assertIn(answer, docs[size][0])
                self.assertEqual(reset, kind == "write" and step <= 4)
        self.assertEqual(len(documents), 4)
        base = pair_trial.command("demo", Path("one.txt"), 0)
        self.assertIn("--chat", base)
        self.assertNotIn("--cache-group", base)
        self.assertEqual(
            pair_trial.command("demo", Path("one.txt"), 1), base + ["--keep-file"]
        )

    def test_runtime_identity(self):
        with tempfile.TemporaryDirectory() as d:
            roots, pair = (Path(d) / name for name in ("roots", "focus-pair"))
            for folder in (roots, pair):
                profile_builder.assemble(
                    folder, **profile_builder.PROFILES[folder.name]
                )
            swift = {
                p.relative_to(roots): p.read_bytes()
                for p in (roots / "swift").rglob("*")
                if p.is_file()
            }
            self.assertTrue(swift)
            self.assertEqual(
                swift,
                {
                    p.relative_to(pair): p.read_bytes()
                    for p in (pair / "swift").rglob("*")
                    if p.is_file()
                },
            )
            client = pair / "ask9.py"
            self.assertEqual(
                hashlib.sha256(client.read_bytes()).hexdigest(), pair_stats.CLIENT
            )
            self.assertIn('cfg.get("active_files")', client.read_text())
            self.assertIn('data["active_files"]=True', (pair / "serve.sh").read_text())
            for flags in ([], ["--context", "sample.txt", "--quick"]):
                bad = subprocess.run(
                    [sys.executable, "-SB", str(client), "demo", "--keep-file", *flags],
                    check=False,
                    text=True,
                    capture_output=True,
                    timeout=10,
                )
                self.assertEqual(bad.returncode, 2)
                self.assertIn("--keep-file needs", bad.stderr)


class ChatHistory(unittest.TestCase):
    def test_conversation_order(self):
        design = list(history_trial.plan())
        self.assertEqual(
            [r[2] for r in design], ["normal", "retain", "retain", "normal"]
        )
        for trial, _, _ in design:
            doc, items = history_trial.prompts(trial)
            self.assertEqual([r[0] for r in items], ["open"] + ["write", "ticket"] * 4)
            self.assertNotIn("\n", "".join(x[1] for x in items))
            self.assertTrue(all(x[2] is None or x[2] in doc for x in items))

    def test_complete_turn_from_terminal(self):
        report = (
            "49,101 input tokens, 48,960 reused. Context used 49,108 of 131,072 tokens.\n"
            "196 ms to first reported token.\n"
            "201 ms to first text, 98.6 tokens/s while streaming, 7 tokens in 0.265 s (26.4 tokens/s including initial delay), finish stop\n"
        )
        process = SimpleNamespace(stderr=io.StringIO(report))
        parsed, raw, log = history_trial.receive(
            process, io.BytesIO(b"old\n123456\n\n"), 4
        )
        self.assertEqual(raw, "123456\n")
        self.assertEqual(parsed["first_text_ms"], 201)
        self.assertEqual(parsed["reply"], "123456")
        self.assertEqual(log, report)
        with self.assertRaises(RuntimeError):
            history_trial.receive(process, io.BytesIO(), 0)

    def test_previous_program(self):
        ids = dialogue_trial.identifiers
        self.assertEqual(ids("No code"), (None, None))
        self.assertEqual(ids("def stop(): ..."), ("stop", None))
        self.assertEqual(
            ids("Example\n```python\nasync def save(\n  path: str, data):\n"),
            ("save", "path"),
        )
        trial = dialogue_trial.steps()
        sent = next(trial)
        self.assertEqual(sent[3], None)
        second = trial.send({"reply": "def mine(text):\n    return text"})
        third = trial.send({"reply": "wrong"})
        self.assertEqual((second[3], third[3]), ("mine", "text"))
        self.assertTrue(third[1][-2]["content"].endswith("wrong"))
        self.assertEqual(len(third[1]), 5)

    def test_no_hidden_content(self):
        source = "A plain answer.\n"
        base = {"role": "assistant", "content": source}
        self.assertEqual(turn_trial.continuation(source, False), base)
        self.assertEqual(
            turn_trial.continuation(source, True),
            {**base, "content": "<think>\n\n</think>\n\n" + source, "reasoning": ""},
        )
        for text in ("", " \t", "<think>foo", "visible</think>"):
            with self.assertRaises(ValueError):
                turn_trial.continuation(text, True)

    def test_independent_conversations(self):
        rows = []
        for size in turn_trial.SIZES:
            seq = turn_trial.steps(size, *recall.archive(size, turn_trial.TRIAL))
            prev = None
            for _ in range(34):
                case, turns, hint, answer, limit, meta = seq.send(prev)
                if meta["kind"] == "follow":
                    self.assertEqual(len(turns), 3)
                    self.assertEqual(
                        turns[-2],
                        turn_trial.continuation(
                            prev["reply"], meta["mode"] == "retain"
                        ),
                    )
                    self.assertEqual(turns[0]["role"], "user")
                    self.assertEqual(meta["salt"], prev["salt"])
                    self.assertEqual(len(answer), 6)
                else:
                    self.assertEqual(len(turns), 1)
                row = {
                    **meta,
                    "case": case,
                    "expected": answer,
                    "limit": limit,
                    "seed": 731,
                    "temperature": 0,
                    "drafts": 4,
                    "reused": 0,
                    "input_tokens": size,
                    "sha256": hashlib.sha256(
                        json.dumps(turns, ensure_ascii=False).encode()
                    ).hexdigest(),
                    "reply": answer or "Reply to " + case,
                    "finish": "stop",
                    "generated": 7,
                    "correct": bool(answer),
                    "prefill_ms": 10,
                }
                if hint:
                    row["tail_tokens"] = 12
                rows.append(row)
                prev = row
            self.assertIsNone(next(seq, None))
        self.assertEqual(len(turn_stats.validate(rows)), 102)
        pairs = list(turn_stats.pairs(rows, lambda row: 27, lambda batch: 0.2))
        self.assertEqual(len(pairs), 24)
        self.assertEqual(sum(p["retain_first"] for p in pairs), 12)
        stats = list(turn_stats.summary(pairs))[-1]
        self.assertEqual(stats["same_history"], 0)
        self.assertEqual(stats["same_answer"], 24)
        self.assertEqual(stats["extra_reuse"], 0)
        rows[2]["reply"] = "Some other response"
        with self.assertRaises((ValueError, AssertionError)):
            turn_stats.validate(rows)


class TextCache(unittest.TestCase):
    def test_continued_declaration(self):
        turns = [
            {"role": "user", "content": "doc\\n" * 8192},
            {"role": "user", "content": "edit"},
            {"role": "assistant", "content": "def foo"},
        ]
        options = {
            "add_generation_prompt": False,
            "continue_final_message": True,
            "enable_thinking": False,
            "tokenize": False,
            "return_dict": False,
        }
        allowed = name_prefill.extend(text_blocks.eligible)
        self.assertFalse(text_blocks.eligible(turns, options))
        self.assertTrue(allowed(turns, options))
        self.assertIs(options["continue_final_message"], True)
        self.assertIs(options["add_generation_prompt"], False)
        for turn in (
            "def f(",
            "class Test",
            "def foo()",
            "hello",
            None,
            [],
            [{"type": "image", "text": "def foo"}],
        ):
            turns[-1]["content"] = turn
            self.assertFalse(allowed(turns, options))
        turns[-1]["content"] = [{"type": "text", "text": "async def verify_ñ"}]
        self.assertTrue(allowed(turns, options))
        for bad in (
            {"add_generation_prompt": True},
            {"enable_thinking": True},
            {"tools": ["x"]},
            {"tokenize": True},
            {"new": 1},
        ):
            self.assertFalse(allowed(turns, {**options, **bad}))
        turns[0]["content"] = "short"
        self.assertFalse(allowed(turns, options))

    def test_pieces(self):
        a, b = text_blocks.PIECE, text_blocks.LIMIT
        for k in (a, a + 1, b):
            sample = "a" * (k - 1) + "\n" + "X012\n" * 4400
            parts = text_blocks.blocks(sample)
            self.assertEqual("".join(parts), sample)
            self.assertEqual(len(parts[0]), k)
            self.assertTrue(all(0 < len(p) <= b for p in parts))
            self.assertTrue(all(p.endswith("\n") for p in parts[:-1]))
        for sample in ("x" * 24000, "echo\n   " * 3600, "你好\n" * 7000):
            self.assertIsNone(text_blocks.blocks(sample))

    def test_invalidate(self):
        tokenizer = SimpleNamespace(
            encode=lambda s, add_special_tokens: list(map(ord, s))
        )
        text = "File 71\n" * 3400
        cache = text_blocks.Encoder(tokenizer)
        first = cache.encode(text)
        info = cache.piece.cache_info()
        self.assertLessEqual(info.currsize, text_blocks.CAPACITY)
        self.assertEqual(first, list(map(ord, text)))
        other = text[:100] + "Z" + text[101:]
        self.assertEqual(cache.encode(other), list(map(ord, other)))
        self.assertGreater(cache.piece.cache_info().hits, info.hits)
        first.clear()
        self.assertEqual(cache.encode(text), list(map(ord, text)))
        self.assertIsNone(cache.encode("short"))
        self.assertIsNone(cache.encode(text * 64))

    def test_opt_in(self):
        opts = {"add_generation_prompt": True, "enable_thinking": False}
        sample = "def fun():\n    return 'Hi'\n" * 1100
        user = [{"role": "user", "content": [{"type": "text", "text": sample}]}]
        tokenizer = SimpleNamespace(
            encode=lambda s, add_special_tokens: list(map(ord, s))
        )

        def render(model, tokenizer, turns, **opts):
            self.assertNotIn("rake_cache_text", opts)
            return [42] if opts.get("tokenize", True) else sample

        marked = text_blocks.wrap(render)
        self.assertEqual(marked(None, tokenizer, user, **opts), [42])
        opts["tokenize"] = False
        self.assertIs(type(marked(None, tokenizer, user, **opts)), str)
        opts["rake_cache_text"] = True

        def encode(tokenizer, prompt, params, *, want_offsets):
            self.assertIs(type(prompt["prompt"]), str)
            return [42]

        def build(ids, prompt):
            self.assertIs(type(prompt["prompt"]), str)
            return ids

        params = SimpleNamespace(
            return_token_offsets=False,
            truncate_prompt_tokens=None,
            pad_prompt_tokens=None,
            add_special_tokens=False,
            do_lower_case=False,
            needs_detokenization=False,
            max_input_tokens=131072,
        )
        prompt = {"prompt": marked(None, tokenizer, user, **opts)}
        self.assertIsInstance(prompt["prompt"], text_blocks.FileText)
        with patch.object(text_blocks, "compatible", return_value=False):
            self.assertEqual(
                text_blocks.reuse(encode, build)(tokenizer, prompt, params), [42]
            )
        with patch.object(text_blocks, "compatible", return_value=True):
            cached = text_blocks.reuse(encode, build)
            with patch("builtins.print"):
                self.assertEqual(
                    cached(tokenizer, prompt, params), list(map(ord, sample))
                )
            for special in (
                {"tools": [1]},
                {"return_dict": True},
                {"enable_thinking": True},
                {"truncate": 42},
                {"chat_template": "custom"},
            ):
                self.assertIs(
                    type(marked(None, tokenizer, user, **{**opts, **special})), str
                )
            user[0]["content"].append({"type": "image_url"})
            self.assertIs(type(marked(None, tokenizer, user, **opts)), str)
            self.assertEqual(cached(tokenizer, prompt, params, want_offsets=True), [42])
            for key, value in (
                ("truncate_prompt_tokens", 55),
                ("max_input_tokens", 100),
                ("add_special_tokens", True),
                ("pad_prompt_tokens", 80),
            ):
                limited = SimpleNamespace(**{**vars(params), key: value})
                self.assertEqual(cached(tokenizer, prompt, limited), [42])

    def test_counterbalance(self):
        jobs = list(input_trial.schedule())
        self.assertEqual(len(jobs), 102)
        for size in input_trial.SIZES:
            rows = [r for r in jobs if r[0]["size"] == size]
            for i in range(1, 17):
                x, y = rows[i], rows[i + 17]
                self.assertEqual(x[1:], y[1:])
                self.assertNotEqual(x[0]["salt"], y[0]["salt"])
                self.assertNotEqual(x[0]["use_blocks"], y[0]["use_blocks"])
                self.assertEqual(len(x[1]), 1 + 2 * max(0, i - 9))
            self.assertEqual(sum(r[0]["use_blocks"] for r in rows[1:17]), 8)


@patch.dict(quiet.os.environ, {"RAKE_WAIT_FOR_BUILD": "0", "RAKE_COOL_GAPS": "0"})
class Preload(unittest.TestCase):
    def test_early_input_skips_request(self):
        with patch("preload9.http.client.HTTPConnection") as factory:
            t = preload9.Preload({"port": 1, "key": "test"}, {}, grace=60)
            self.assertIn("Skipped", t.finish())
            factory.return_value.connect.assert_not_called()
            factory.return_value.request.assert_not_called()
            t.close()
            self.assertFalse(t.thread.is_alive())

    def test_one_token_preserves_body_and_namespace(self):
        body = {
            "cache_salt": "A",
            "stream_options": {"include_usage": True},
            "stream": True,
            "temperature": 0.7,
            "max_tokens": 256,
            "vllm_xargs": {"rake_suffix": 23, "rake_keep_file": 1},
            "messages": [{"role": "user", "content": "attachment\n\nRead this file."}],
        }
        original = json.dumps(body)
        for status, expected in ((200, "1 token discarded"), (500, "failed")):
            with (
                self.subTest(status=status),
                patch("preload9.http.client.HTTPConnection") as factory,
            ):
                conn = factory.return_value
                res = conn.getresponse.return_value
                res.status = status
                res.read.return_value = (
                    b'{"usage":{"prompt_tokens":1050,"completion_tokens":1}}'
                )
                reader = preload9.Preload({"port": 1, "key": "test"}, body, grace=0)
                reader.thread.join(timeout=2)
                self.assertIn(expected, reader.finish())
                self.assertEqual(json.dumps(body), original)
                method, endpoint, payload, headers = conn.request.call_args.args
                self.assertEqual((method, endpoint), ("POST", "/v1/chat/completions"))
                self.assertEqual(headers["Authorization"], "Bearer test")
                received = json.loads(payload)
                expected_body = dict(body, temperature=0, max_tokens=1, stream=False)
                del expected_body["stream_options"]
                self.assertEqual(received, expected_body)
                conn.close.assert_called_once()

    def test_cli_and_backend(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("focus-fast", "focus-ready"):
                profile_builder.assemble(root / name, **profile_builder.PROFILES[name])
            previous, new = root / "focus-fast", root / "focus-ready"
            for file in previous.rglob("*"):
                if file.is_file() and file.name not in (
                    "README.md",
                    "ask9.py",
                    "SHA256SUMS",
                ):
                    self.assertEqual(
                        file.read_bytes(),
                        (new / file.relative_to(previous)).read_bytes(),
                        file,
                    )
            self.assertTrue((new / "preload9.py").is_file())
            for flags in (
                [],
                ["--chat"],
                ["--context", "doc"],
                ["--chat", "--context", "doc", "--quick"],
            ):
                reply = subprocess.run(
                    [sys.executable, "-SB", "ask9.py", "test", "--preload", *flags],
                    check=False,
                    cwd=new,
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(reply.returncode, 2)
                self.assertIn("--preload needs", reply.stderr)

    def test_pair_plan_and_timing(self):
        plan = list(preload_trial.plan())
        self.assertEqual(len(plan), 18)
        self.assertEqual(len({r["salt"] for r in plan}), 18)
        groups = [(r["size"], r["delay"], r["mode"]) for r in plan]
        self.assertCountEqual(
            groups,
            itertools.product(
                preload_trial.SIZES, preload_trial.DELAYS, ("plain", "preload")
            ),
        )
        result = preload_trial.parse(
            "File preload took 34.662 s, 65533 input tokens, 0 reused, 1 token discarded.\n"
            "123456\n65,531 input tokens, 65,408 reused. Context used 65,538 of 131,072 tokens.\n"
            "Client setup took 24500 ms, included in the times below.\n"
            "24598 ms to first reported token.\n"
            "24601 ms to first text, 121.0 tokens/s while streaming, 7 tokens in 24.645 s (0.3 tokens/s including initial delay), finish stop\n"
        )
        self.assertEqual(
            (result["reply"], result["reused"], result["text_ms"]),
            ("123456", 65408, 24601),
        )


class ModeSwitches(unittest.TestCase):
    def test_alternation_and_namespaces(self):
        commands = list(mixed_commands.schedule())
        self.assertEqual(len(commands), 48)
        self.assertEqual(len({c["case"] for c in commands}), 48)
        self.assertEqual(len({c["group"] for c in commands}), 6)
        for size, slot in itertools.product(mixed_commands.SIZES, (0, 1)):
            path = [r for r in commands if (r["size"], r["slot"]) == (size, slot)]
            self.assertEqual([c["turn"] for c in path], list(range(8)))
            self.assertTrue(
                all(a["role"] != b["role"] for a, b in itertools.pairwise(path))
            )
        pairs = list(
            mixed_stats.pairs(
                [
                    {
                        **c,
                        "input": c["size"],
                        "expected": "ok",
                        "reused": 0,
                        "reply": "ok",
                        "first_text_ms": 10,
                        "finish": "stop",
                        "command_s": 0.1,
                        "exact": 1,
                    }
                    for c in commands
                ]
            )
        )
        self.assertEqual(len(pairs), 24)
        self.assertEqual(sum(p["first_pair"] for p in pairs), 6)

    def test_repeat_arms(self):
        rows = list(repeat_query.design())
        self.assertEqual(len(rows), 40)
        for _, block in itertools.groupby(rows, key=lambda r: r["group"]):
            start, *checks = list(block)
            self.assertEqual(start["turn"], 0)
            self.assertEqual(
                {(c["task"], c["raw"]) for c in checks},
                set(itertools.product((0, 1), (False, True))),
            )
            self.assertFalse(any(c["preload"] for c in checks))
            self.assertEqual(start["preload"], start["opener"] == "preload")

    def test_recheck_asks_identical_questions(self):
        src = source_trials.collect()
        files = {n: source_trials.archive(n, src) for n in mixed_commands.SIZES}
        rows = list(recheck_trial.plan(files))
        self.assertEqual(len(rows), 192)
        self.assertEqual(len({row["case"] for row in rows}), 192)
        seen = set()
        for n, block in itertools.groupby(rows, key=lambda r: r["size"]):
            group = list(block)
            fresh = [r for r in group if r["mode"] == "cold"]
            self.assertEqual(len(fresh), 12)
            self.assertEqual(sum(r["novel"] for r in fresh), 8)
            for row in fresh:
                key = (row["path"], row["subject"])
                self.assertNotIn(key, seen)
                seen.add(key)
                target = recheck_trial.inputs(row, files[n], [])
                warm = [r for r in group if r["turn"] and r["task"] == row["task"]]
                self.assertEqual(len(warm), 4)
                self.assertEqual(sum(r["replay"] for r in warm), 2)
                for arm in warm:
                    self.assertEqual(recheck_trial.inputs(arm, files[n], []), target)
                    self.assertNotEqual(arm["group"], row["group"])

    def test_replay_only_reduces_a_limit(self):
        for size, point in ((32943, 32256), (48719, 48384), (64689, 64512)):
            self.assertEqual(replay_tail.ceiling(size, 45), point)
            self.assertEqual(replay_tail.ceiling(size, 45, point - 1), point - 1)
        for tail in (0, False, True, 40000, -1, None):
            with self.assertRaises(ValueError):
                replay_tail.ceiling(32943, tail)

    def test_pairing_uses_real_archive(self):
        data = source_trials.collect()
        edits = list(edit_cases.cases())
        for row in mixed_commands.schedule():
            archive = source_trials.archive(row["size"], data)
            payload, edit, answer = mixed_commands.inputs(row, archive, edits)
            flags = mixed_commands.flags(row, "test", "attachment", edit)
            self.assertIn("--keep-file", flags)
            self.assertIn(row["group"], flags)
            self.assertNotIn("--quick", flags)
            if row["role"] == "edit":
                self.assertNotIn(payload, archive)
                self.assertIn("--source-drafts", flags)
                self.assertIn("13", flags)
                self.assertIsNotNone(edit)
            else:
                self.assertRegex(answer, "^[a-z_]+$")
                self.assertNotIn("--source-drafts", flags)
                self.assertIsNone(edit)


class ContextOrder(unittest.TestCase):
    def test_static_order(self):
        paths = ["lib/a.py", "lib/b.py", "lib/c.py", "lib/d.py"]
        active = ["lib/c.py", "lib/a.py"]
        self.assertEqual(
            pack_context.ordered(paths, active), [paths[i] for i in (1, 3, 2, 0)]
        )
        self.assertEqual(pack_context.ordered(paths, []), paths)
        for bad in (
            ["/tmp/y"],
            ["../y"],
            ["bad\nname"],
            ["."],
            ["lib/x", "./lib/x"],
            ["x === y"],
            [],
        ):
            with self.assertRaises(ValueError):
                pack_context.ordered(bad, [])
        for end in (["x"], active * 2):
            with self.assertRaises(ValueError):
                pack_context.ordered(paths, end)
        with self.assertRaises(ValueError):
            pack_context.render(paths, [], lambda _: "\x00foo")

    def test_real_files(self):
        script = Path(pack_context.__file__).resolve()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "src"
            src.mkdir()
            (src / "a").write_bytes("one\r\nΔ".encode())
            (src / "b").write_bytes(b"two")
            (src / "escape").symlink_to(root / "outside")
            (root / "outside").write_bytes(b"out")

            def run(*args):
                return subprocess.run(
                    [sys.executable, "-SB", str(script), *args],
                    cwd=src,
                    capture_output=True,
                    check=False,
                )

            answer = run("--active", "a", "a", "b")
            self.assertEqual(answer.returncode, 0, answer.stderr)
            self.assertTrue(
                answer.stdout.endswith("\n=== b ===\ntwo\n=== a ===\none\r\nΔ".encode())
            )
            for bad in ("missing", "escape", "../outside"):
                result = run("a", bad)
                self.assertTrue(result.returncode)
                self.assertEqual(result.stdout, b"")

    def test_planned_edits(self):
        files = source_trials.collect()
        commands = list(arrange_trial.plan(files))
        self.assertEqual(len(commands), 90)
        by_size = {}
        fake = []
        for spec, text, question, want in commands:
            n, mode, turn = spec["size"], spec["mode"], spec["turn"]
            if not turn:
                by_size[n, mode] = text
                if mode == "original":
                    self.assertEqual(text, source_trials.archive(n, files))
            before = by_size[n, mode]
            self.assertEqual(spec["phase"] == "edit", before != text)
            if before != text:
                first = spec["first_change"]
                self.assertEqual(before[:first], text[:first])
                self.assertNotEqual(before[first], text[first])
                number = first
                while text[number - 1].isdigit():
                    number -= 1
                self.assertTrue(text.startswith(want, number))
            self.assertIn(spec["path"], question)
            fake.append(
                {
                    **spec,
                    "expected": want,
                    "reply": want,
                    "finish": "stop",
                    "exact": 1,
                    "command_s": 2,
                    "checks_s": 1,
                    "first_text_ms": 900,
                    "input": n,
                    "reused": 100 if turn else 0,
                }
            )
        for n in source_trials.SIZES:

            def sections(mode, n=n):
                return by_size[n, mode].split("\n=== ")[1:]

            self.assertCountEqual(sections("original"), sections("active"))
            self.assertEqual(
                [p.split(" ===\n", 1)[0] for p in sections("active")[-3:]],
                list(arrange_trial.ACTIVE),
            )
        paired = list(arrange_stats.pairs(fake))
        self.assertEqual(len(paired), 45)
        totals = [
            r
            for r in arrange_stats.summary(paired)
            if r["size"] == "all" and r["method"] == "tail"
        ]
        self.assertEqual([r["commands"] for r in totals], [9, 6, 3, 27, 45])
        self.assertEqual(totals[-1]["correct"], 45)
        self.assertEqual(totals[-1]["misses"], 3)

    def test_packing_schedule(self):
        jobs = list(pack_trial.plan())
        self.assertEqual(len(jobs), 75)
        for n in source_trials.SIZES:
            cases = [r for r in jobs if r[0] == n]
            for idx in range(5):
                self.assertCountEqual(
                    [row[2] for row in cases[idx::5]], pack_trial.METHODS
                )
                self.assertCountEqual(
                    [row[2] for row in cases if row[1] == idx], pack_trial.METHODS
                )
            for _, _, method, marked, mode, options in cases:
                self.assertEqual(len(marked), 3 if method in ("active", "both") else 0)
                self.assertEqual(options.count("--active"), len(marked))
                self.assertEqual(
                    mode,
                    "end"
                    if method == "both"
                    else method
                    if method in ("front", "end")
                    else "none",
                )
                self.assertEqual(options.count("--python-index"), int(mode != "none"))

    def test_index_after_moving_files(self):
        files = source_trials.collect()
        baseline = {}
        fake = []
        for spec, text, prompt, answer in arrange_trial.plan(files, joined=True):
            n, turn = spec["size"], spec["turn"]
            indexed = spec["mode"] == "indexed"
            plain, marker, index = text.partition("\nPython function index\n\n")
            self.assertEqual(bool(marker), indexed)
            if indexed:
                self.assertIn(spec["path"] + "\n", index)
                self.assertIn("def " + spec["subject"] + "(", index)
            key = n, turn
            unit = plain, prompt, answer
            self.assertEqual(baseline.setdefault(key, unit), unit)
            fake.append(
                dict(
                    spec,
                    expected=answer,
                    reply=answer,
                    finish="stop",
                    exact=1,
                    command_s=2,
                    checks_s=1,
                    first_text_ms=1000,
                    input=n + int(indexed),
                    reused=100 if turn else 0,
                )
            )
        self.assertEqual(len(baseline), 45)
        paired = list(arrange_stats.pairs(fake, joined=True))
        self.assertEqual(len(paired), 45)
        totals = list(arrange_stats.summary(paired, joined=True))
        self.assertEqual([r["method"] for r in totals[-2:]], ["tail", "indexed"])
        self.assertEqual(totals[-1]["correct"], 45)
        self.assertEqual(
            sum(r["same_reply"] for r in arrange_stats.repeat(fake, fake)), 45
        )
        fake[0]["expected"] = "unexpected"
        with self.assertRaises(ValueError):
            list(arrange_stats.pairs(fake, joined=True))

    def test_signatures(self):
        code = (
            'def one(a: str = ":", **kw): return a\n'
            "class C:\n    def method(self): pass\n"
            "async def two(\n    n:int=2, f=lambda x: x[1:4],\n):\n"
            "    def nested(): pass\n"
        )
        self.assertEqual(
            list(pack_context.declarations("p.py", code)),
            [
                'def one(a: str = ":", **kw):',
                "async def two(\n    n:int=2, f=lambda x: x[1:4],\n):",
            ],
        )
        with self.assertRaises(SyntaxError):
            pack_context.render(["a.py"], [], lambda _: "def unfinished(", index="end")
        with self.assertRaises(ValueError):
            pack_context.render(["a.py"], [], lambda _: "", index="wrong")
        self.assertNotIn(
            "function index",
            pack_context.render(["a.txt"], [], lambda _: code, index="end"),
        )
        # No Python is parsed when the option is off.
        self.assertIn(
            "def unfinished(",
            pack_context.render(["a.py"], [], lambda _: "def unfinished("),
        )

    def test_question_sets_and_position(self):
        files = source_trials.collect()
        checks = {}
        expected = {}
        by_size = {}
        fake = []
        for spec, text, prompt, want in index_trial.plan(files):
            n, arm = spec["size"], spec["position"]
            if not spec["turn"]:
                by_size[n, arm] = text
            self.assertEqual(text, by_size[n, arm])
            if spec["turn"]:
                pair = (spec["path"], spec["subject"])
                checks.setdefault(pair, set()).add(arm)
                self.assertEqual(
                    expected.setdefault(pair, (prompt, want)), (prompt, want)
                )
            fake.append(
                {
                    **spec,
                    "expected": want,
                    "reply": want,
                    "finish": "stop",
                    "exact": 1,
                    "command_s": 1.5,
                    "first_text_ms": 160,
                    "input": n,
                    "reused": n - 64 if spec["turn"] else 0,
                }
            )
        self.assertEqual(len(fake), 225)
        self.assertEqual(len(checks), 72)
        self.assertTrue(all(v == set(index_trial.POSITIONS) for v in checks.values()))
        for n in source_trials.SIZES:
            original = source_trials.archive(n, files)
            header = original.split("\n=== ", 1)[0]
            self.assertEqual(original, by_size[n, "none"])
            entry = by_size[n, "end"].removeprefix(original)
            self.assertIn("Python function index", entry)
            self.assertEqual(
                by_size[n, "front"], header + entry + original.removeprefix(header)
            )
        paired = list(declaration_stats.pairs(fake))
        total = [
            r
            for r in declaration_stats.summary(fake, paired)
            if r["size"] == r["subset"] == "all"
        ]
        self.assertEqual(len(total), 3)
        for summary in total:
            self.assertEqual(
                (summary["correct"], summary["elapsed_commands_s"]), (72, 112.5)
            )

    def test_calls_inside_functions(self):
        for expr, name in (
            ("outer(inner())", "outer"),
            ("value.strip().upper()", "strip"),
            ("make().run()", "make"),
            ("'nothing here'", None),
        ):
            code = f"def fn(arg=default()):\n    return {expr}\n"
            query = body_trial.body_question("test.py", code, "fn")
            if name:
                self.assertEqual(query[1], name)
            else:
                self.assertIsNone(query)
        with self.assertRaises(TypeError):
            body_trial.body_question("f.py", "def fn(): return f[0]()", "fn")
        files = source_trials.collect()
        baseline = {
            (r["size"], r["position"]): text
            for r, text, _, _ in index_trial.plan(files)
            if not r["turn"]
        }
        questions = {}
        total = 0
        for row, text, prompt, answer in body_trial.plan(files):
            key = row["size"], row["position"]
            self.assertEqual(text, baseline[key])
            total += 1
            if not row["turn"]:
                continue
            task = row["path"], row["subject"]
            questions.setdefault(task, {})[row["position"]] = (prompt, answer)
        self.assertEqual((total, len(questions)), (146, 70))
        for arms in questions.values():
            self.assertEqual(arms["none"], arms["end"])

    def test_questions_with_code_in_the_request(self):
        files = source_trials.collect()
        questions = {}
        for row, text, prompt, expected in locate_trial.plan(files):
            self.assertEqual(text, source_trials.archive(row["size"], files))
            if not row["turn"]:
                continue
            phases = questions.setdefault((row["path"], row["subject"]), {})
            phases[row["position"]] = (prompt, expected)
        self.assertEqual(len(questions), 70)
        for (path, name), phases in questions.items():
            self.assertEqual(set(phases), set(locate_trial.MODES))
            original = body_trial.body_question(path, files[path], name)
            self.assertEqual(original, phases["original"])
            short, ref = phases["short"]
            self.assertLess(len(short), len(original[0]))
            self.assertEqual(ref, original[1])
            source = locate_trial.excerpt(path, name, files[path])
            self.assertIn("def " + name + "(", source)
            self.assertEqual(phases["excerpt"], (source + short, ref))

    def test_long_chat_priority_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / name for name in ("pool90", "follow90")]
            for root in roots:
                profile_builder.assemble(root, **profile_builder.PROFILES[root.name])
            worker = Path("swift/rake_swift/active_files.py")
            policies = [(root / worker).read_text() for root in roots]
            self.assertEqual(policies[0].replace("68608", "73728"), policies[1])
            first, second = [
                {
                    path.relative_to(root): path.read_bytes()
                    for path in root.rglob("*")
                    if path.is_file()
                    and path.name != "SHA256SUMS"
                    and path.relative_to(root) != worker
                }
                for root in roots
            ]
            self.assertEqual(first, second)
            for root, limit in zip(roots, (68608, 73728), strict=True):
                wanted = runpy.run_path(str(root / worker))["wanted"]
                params = SimpleNamespace(extra_args={"rake_keep_file": 1})
                request = SimpleNamespace(sampling_params=params)
                for n in (16383, 16384, 68608, 68609, 73728, 73729, 131072):
                    request.num_prompt_tokens = n
                    self.assertEqual(wanted(request), 16384 <= n <= limit)
                request.num_prompt_tokens = limit
                for flag in (None, 0, True, 1.0, "1"):
                    params.extra_args = {"rake_keep_file": flag}
                    self.assertFalse(wanted(request))

    def test_refreshing_a_turn_does_not_change_messages(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = []
            args = SimpleNamespace(
                drafts="4",
                edit=False,
                seed=731,
                temperature=0,
                max_tokens=896,
                source_drafts=False,
                cache_group=None,
                no_text_cache=False,
            )
            chat = SimpleNamespace(messages=lambda text: ["prefix", text])
            ready = SimpleNamespace(options=lambda *a, **kw: {})
            for name in ("follow90", "turn90"):
                root = Path(tmp) / name
                profile_builder.assemble(root, **profile_builder.PROFILES[name])
                script = root / "ask9.py"
                code = ast.parse(script.read_text())
                func = next(
                    f
                    for f in code.body
                    if isinstance(f, ast.FunctionDef) and f.name == "make_request"
                )
                globals_for_client = {
                    "args": args,
                    "session": chat,
                    "ready9": ready,
                    "mode": "normal",
                    "cfg": {},
                }
                isolated = root / "request_under_test.py"
                isolated.write_text(ast.unparse(func))
                scripts.append(
                    runpy.run_path(str(isolated), globals_for_client)["make_request"]
                )
            dialog = SimpleNamespace(suffix_length=lambda cfg, q: 97)
            with patch.dict(sys.modules, {"dialog": dialog}):
                for attached, history, enabled in itertools.product((0, 1), repeat=3):
                    chat.prefix = "doc" if attached else ""
                    chat.history = ["intro"] if history else []
                    args.keep_file = bool(enabled)
                    (before, a), (after, b) = [send("lookup") for send in scripts]
                    self.assertEqual(before, after)
                    tag = b["vllm_xargs"].pop("rake_turn_tail", None)
                    self.assertEqual(
                        tag, 1 if attached and history and enabled else None
                    )
                    self.assertEqual(a, b)

    def test_partial_agreement_on_growing_chats(self):
        folder = profile_builder.HERE / "data/room90/growing"
        base = list(growing_stats.commands(folder))
        source = [dict(row) for row in base]
        source[2]["reply"] += "!"
        source[3]["history"] = "different history"
        source[4]["output"] -= 1
        items = list(growing_stats.pairs(base, source))
        totals = list(growing_stats.summary(items, "extended"))[-2:]
        self.assertEqual([s["profile"] for s in totals], ["room90", "follow90"])
        for s in totals:
            self.assertEqual((s["same_reply"], s["same_history"]), (33, 33))
            self.assertEqual((s["matched"], s["graded"]), (31, 18))
            self.assertAlmostEqual(
                s["matched_s"],
                sum(r["client_s"] for i, r in enumerate(base) if i not in (2, 3, 4)),
            )
            self.assertAlmostEqual(
                s["same_history_first_s"],
                sum(r["first_ms"] for i, r in enumerate(base) if i != 3) / 1000,
            )
        source[5]["input"] += 1
        with self.assertRaises(ValueError):
            list(growing_stats.pairs(base, source))

    def test_skip_only_a_recognized_marker(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "prior90"
            profile_builder.assemble(root, **profile_builder.PROFILES[root.name])
            code = root / "swift/rake_swift/active_files.py"
            stable = runpy.run_path(str(code))["stable_turn"]
            marker = [248068, 271, 248069, 271]
            for base in (16384, 65024, 69888, 73664):
                risky = 0
                for length in range(base, base + 64):
                    req = SimpleNamespace(
                        num_prompt_tokens=length,
                        prompt_token_ids=[71] * (length - len(marker)) + marker,
                    )
                    pos = stable(req)
                    self.assertEqual(pos % 64, 0)
                    self.assertTrue(pos <= length - 4 < pos + 64)
                    risky += pos != (length - 1) // 64 * 64
                    req.prompt_token_ids[-1] += 1
                    self.assertEqual(stable(req), 0)
                    req.prompt_token_ids = None
                    self.assertEqual(stable(req), 0)
                self.assertEqual(risky, 3)

    def test_prompt_key_includes_one_more_token(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "alignkey"
            profile_builder.assemble(
                root, recorded=root.name, **profile_builder.PROFILES[root.name]
            )
            code = root / "swift/rake_swift/active_files.py"
            stable = runpy.run_path(str(code))["stable_turn"]
            marker = [248068, 271, 248069, 271]
            for offset in range(64):
                length = 69184 + offset
                req = SimpleNamespace(
                    num_prompt_tokens=length,
                    prompt_token_ids=[0] * (length - 4) + marker,
                )
                position = stable(req, 1)
                self.assertEqual(position % 64, 0)
                self.assertTrue(position + 1 <= length - 4 < position + 65)
                self.assertEqual(position < (length - 1) // 64 * 64, 1 <= offset <= 4)
                for unknown in (None, 0, True, 2):
                    self.assertEqual(stable(req, unknown), 0)
                req.prompt_token_ids[-2] = 1
                self.assertEqual(stable(req, 1), 0)

    def test_write_only_for_a_real_followup_needing_a_prior_boundary(self):
        from turn_hint import MARKER, extra_boundary

        opts = {"rake_keep_file": 1, "rake_turn_tail": 1}
        for offset in range(64):
            n = 68800 + offset
            r = SimpleNamespace(
                num_prompt_tokens=n,
                prompt_token_ids=[0] * (n - 4) + list(MARKER),
            )
            self.assertEqual(extra_boundary(r, opts, 1), 5 if 1 <= offset <= 4 else 0)
            for args in (
                {},
                {"rake_suffix": 23, **opts},
                {**opts, "rake_turn_tail": True},
                {**opts, "rake_keep_file": 0},
                {**opts, "rake_boundary": "none"},
            ):
                self.assertFalse(extra_boundary(r, args, 1))
            for lookahead in (0, True, 2):
                self.assertFalse(extra_boundary(r, opts, lookahead))
            r.prompt_token_ids[-1] = 0
            self.assertFalse(extra_boundary(r, opts, 1))
            r.prompt_token_ids.pop()
            self.assertFalse(extra_boundary(r, opts, 1))

    def test_controlled_question_lengths(self):
        import alignment_trial

        commands = list(alignment_trial.plan())
        self.assertEqual(len(commands), 20)
        schedule = alignment_trial.logs()
        self.assertFalse(set(alignment_trial.SEEDS) & set(growing_trial.SEEDS))
        for i, (name, step, _, reset, text, expected) in enumerate(commands):
            self.assertEqual((name, step), ("AB"[i % 2], i // 2))
            self.assertNotIn("\n", text)
            self.assertIn(expected, schedule[name][0])
            self.assertFalse(reset)
        for label in "AB":
            targets = [alignment_trial.target(label, step) for step in range(1, 10)]
            self.assertEqual(
                sorted(n % 64 for n in targets[:-1]), [0, 1, 2, 3, 4, 5, 32, 63]
            )
            self.assertEqual(targets[-1], 70353)
            self.assertTrue(
                all(68608 < a < b < 73728 for a, b in itertools.pairwise(targets))
            )
        folder = profile_builder.HERE / "data"
        for old, new in (("alignend", "turn90"), ("alignsafe", "prior90")):
            self.assertEqual(
                (folder / old / "manifest.txt").read_bytes(),
                (folder / new / "manifest.txt").read_bytes(),
            )

    def test_capture_can_start_before_fixture_preparation(self):
        from report import require

        rows = [
            {"epoch": 110.0, "start": 10.0, "end": 11.0, "checks_s": 1.0},
            {"epoch": 113.0, "start": 13.0, "end": 16.0, "checks_s": 0.5},
        ]
        samples = [(t, 100.0) for t in range(106, 117)]
        self.assertEqual(board.chat_window(rows, samples, require), (3.0, 0.0))
        # Equal durations alone cannot detect a capture shifted by four seconds.
        shifted = [(t, 100.0) for t in range(105, 113)]
        with self.assertRaises(ValueError):
            board.chat_window(rows, shifted, require)
        with self.assertRaises(ValueError):
            board.chat_window(rows, samples[6:], require)
        rows[1]["epoch"] += 0.5
        with self.assertRaises(ValueError):
            board.chat_window(rows, samples, require)

    def test_prefill_workspace_and_paired_order(self):
        folder = profile_builder.HERE / "data/heads"
        rows = list(gpu_stats.grouped_heads(folder))
        self.assertEqual(len(rows), 18)
        for item in rows:
            self.assertEqual(item["workspace_mib"], 64 * item["kv_heads_per_call"])
            self.assertEqual((item["exact"], item["repeats"]), (1, 9))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "source.check").write_bytes((folder / "source.check").read_bytes())
            raw = (folder / "heads.check").read_text().splitlines()
            record = json.loads(raw[0])
            record["trials_ms"] = [sorted(r) for r in record["trials_ms"]]
            raw[0] = json.dumps(record)
            (root / "heads.check").write_text("\n".join(raw) + "\n")
            with self.assertRaises(ValueError):
                list(gpu_stats.grouped_heads(root))

    def test_count_only_memory_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            for before, after, fraction in (
                ("pool90", "head2", "0.90"),
                ("prior90", "return91", "0.91"),
            ):
                roots = [Path(temp) / name for name in (before, after)]
                for directory in roots:
                    profile_builder.assemble(
                        directory, **profile_builder.PROFILES[directory.name]
                    )
                a, b = [
                    {
                        str(p.relative_to(root)): p.read_bytes()
                        for p in root.rglob("*")
                        if p.is_file() and p.name != "SHA256SUMS"
                    }
                    for root in roots
                ]
                delta = {
                    "swift/rake_swift/mixed.py",
                    "swift/rake_swift/head_prefill.py",
                }
                if before == "prior90":
                    delta.add("swift/launch.sh")
                self.assertEqual(
                    {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}, delta
                )
                self.assertIn(b"group=2", b["swift/rake_swift/mixed.py"])
                self.assertIn(
                    ("RAKE_GPU_FRACTION=" + fraction).encode(), b["swift/launch.sh"]
                )
            with self.assertRaises(ValueError):
                profile_builder.assemble(
                    Path(temp) / "bad",
                    **profile_builder.PROFILES["prior90"],
                    extra_pool=True,
                )

    def test_switching_after_the_last_answer(self):
        import return_trial

        chats = list(return_trial.plan())
        self.assertEqual(chats[:34], list(growing_trial.plan()))
        self.assertEqual([x[0] for x in chats[34:]], list("ABABAB"))
        self.assertEqual(chats[33][0], "B")
        for label, (document, keys) in return_trial.logs().items():
            seen = {c[4] for c in chats[:34] if c[0] == label}
            more = [c for c in chats[34:] if c[0] == label]
            for i, c in enumerate(more, 9):
                self.assertEqual(c[1:4], (i, "ticket", False))
                self.assertNotIn(c[4], seen)
                self.assertIn(c[5], document)
                self.assertEqual(c[5], keys[return_trial.EXTRA[i - 9]])
                seen.add(c[4])

    def test_switch_audit_checks_both_openings(self):
        folder = profile_builder.HERE / "data"
        source = folder / "prior90/growing"
        regular = folder / "return90/returning"
        left = list(growing_stats.commands(source))
        right = list(growing_stats.commands(regular))
        pairs = list(growing_stats.returning_pairs(source, left, regular, right))
        self.assertEqual(len(pairs), len(left))
        self.assertTrue(all(p["same_token_ids"] for p in pairs[:2]))
        # The first two requests appear only as previous inputs in the receipts.
        with tempfile.TemporaryDirectory() as temp:
            altered = Path(temp) / "returning"
            altered.mkdir()
            receipts = (regular / "tokens.jsonl").read_text().splitlines()
            for prior in (1, 2):
                changed = list(map(json.loads, receipts))
                row = next(r for r in changed if r["previous"] == prior)
                row["left_digest"] = "0" * 64
                (altered / "tokens.jsonl").write_text(
                    "\n".join(map(json.dumps, changed)) + "\n"
                )
                with self.assertRaises(ValueError):
                    list(growing_stats.returning_pairs(source, left, altered, right))

    def test_baseline_replay_and_measured_clock(self):
        folder = profile_builder.HERE / "data"
        base = list(growing_stats.commands(folder / "room90/growing"))
        for name in ("fixedbase", "fixedfile", "fixedturn"):
            measured = list(growing_stats.commands(folder / name / "growing"))
            summary = list(growing_stats.fixed_summary(base, measured))
            self.assertEqual(summary[-1]["correct"], 18)
            for row in summary:
                self.assertAlmostEqual(
                    row["first_s"] + row["after_first_s"], row["client_s"]
                )
            if name == "fixedbase":
                self.assertEqual(summary[-1]["matched"], 34)
                self.assertTrue(
                    all(
                        a["reused"] == b["reused"]
                        for a, b in zip(base, measured, strict=True)
                    )
                )

    def test_marker_at_the_last_switch(self):
        folder = profile_builder.HERE / "data/turn90/growing"
        rows = list(growing_stats.commands(folder))
        tokens = list(growing_stats.token_boundaries(folder, rows))
        self.assertEqual([t["turn"] for t in tokens if t["beyond_match"]], [33])
        miss = tokens[-2]
        self.assertEqual(
            (miss["previous"], miss["common"], miss["found"], miss["last_safe"]),
            (28, 69950, 69952, 69888),
        )
        rows[-2]["reused"] = 69952
        with self.assertRaises(ValueError):
            list(growing_stats.token_boundaries(folder, rows))

    def test_fixed_chat_commits_reference_after_stream(self):
        import shutil

        here = profile_builder.HERE
        source = here / "data/room90/growing/commands.jsonl"
        data = [json.loads(row) for row in source.read_text().splitlines()]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "probe").mkdir()
            (root / "room90/growing").mkdir(parents=True)
            shutil.copy(here / "replay_chats.py", root / "probe")
            shutil.copy(source, root / "room90/growing")
            shutil.copy(here.parent / "context/dialog.py", root)
            shutil.copy(here / "reload_file.py", root)
            (root / "ask9.py").write_text(
                """import json, sys
from pathlib import Path
from reload_file import FileSession
assert sys.argv == ["ask9.py", "test", "--chat"]
session = FileSession(Path("attachment.txt"), chat=True)
for line in sys.stdin:
    turns = session.messages(line.rstrip())
    session.commit(turns, "newly streamed output")
print(json.dumps(session.history))
"""
            )
            for label, (text, _) in growing_trial.logs().items():
                (root / "attachment.txt").write_text(text.removesuffix("\n\n"))
                records = [r for r in data if r["size"] == label]
                cmd = [
                    sys.executable,
                    "-SB",
                    "probe/replay_chats.py",
                    "--client",
                    label,
                    "test",
                    "--chat",
                ]
                output = subprocess.check_output(
                    cmd,
                    cwd=root,
                    input="\n".join(r["prompt"] for r in records),
                    text=True,
                )
                turns = json.loads(output)
                self.assertEqual(
                    [r["content"] for r in turns[1::2]], [r["reply"] for r in records]
                )
                self.assertEqual(turns[0]["content"], text + records[0]["prompt"])
                invalid = subprocess.run(
                    cmd,
                    cwd=root,
                    input="different question",
                    check=False,
                    text=True,
                    capture_output=True,
                )
                self.assertNotEqual(invalid.returncode, 0)
                self.assertIn("question differs", invalid.stderr)

    def test_replay_uses_only_actual_answers_for_scoring(self):
        import shutil

        folder = profile_builder.HERE / "data/room90/growing"
        reference = list(growing_stats.commands(folder))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copytree(folder, root / "room90/growing")
            trial = root / "fixedbase/growing"
            shutil.copytree(folder, trial)
            shutil.copy(folder.parent / "manifest.txt", trial.parent)
            path = trial / "commands.jsonl"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            rows = [json.loads(s) for s in path.read_text().splitlines()]
            for row in rows:
                row.update(actual_reply=row["reply"], source_sha256=digest)
            rows[3]["actual_reply"] = "wrong ticket"

            def reload():
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                return list(growing_stats.commands(trial))

            live = reload()
            totals = list(growing_stats.fixed_summary(reference, live))
            self.assertEqual([x["turns"] for x in totals], [2, 32, 34])
            self.assertEqual([x["correct"] for x in totals], [2, 15, 17])
            self.assertEqual([x["matched"] for x in totals], [2, 31, 33])
            self.assertEqual([x["reloads"] for x in totals], [0, 2, 2])
            self.assertEqual(live[3]["reply"], "wrong ticket")
            self.assertEqual(live[4]["history"], reference[4]["history"])
            for key in ("source_sha256", "reply", "history", "input"):
                original = rows[3][key]
                rows[3][key] = "corrupted"
                with self.assertRaises(ValueError):
                    reload()
                rows[3][key] = original

    def test_two_growing_chats(self):
        runs = list(growing_trial.plan())
        self.assertEqual(len(runs), 34)
        files = growing_trial.logs()
        for name in ("A", "B"):
            items = [r for r in runs if r[0] == name]
            self.assertEqual([x[2] for x in items], ["open"] + ["write", "ticket"] * 8)
            self.assertFalse(any(x[3] for x in items))
            for _, _, _, _, _, want in items:
                if want:
                    self.assertIn(want, files[name][0])
        self.assertNotEqual(files["A"][0], files["B"][0])


class SuffixRows(unittest.TestCase):
    def test_design(self):
        sequence = list(rows_trial.plan())
        self.assertEqual(len(sequence), 50)
        self.assertEqual([r["serial"] for r in sequence], list(range(1, 51)))
        self.assertEqual(len({r["salt"] for r in sequence}), 25)
        for n in rows_trial.SIZES:
            first = [
                r["variant"]
                for r in sequence
                if r["size"] == n and r["kind"] == "open" and r["order"] == 0
            ]
            self.assertCountEqual(first, ["full", "tail"] * 2)
        self.assertEqual(capture.plan("rows16"), ("rows",))
        self.assertEqual(capture.arguments("rows", "rows16")[0].name, "rows_trial.py")

    def test_outputs_are_sliced_only_for_the_selected_group(self):
        class Tensor:
            ndim = 2

            def __init__(self, n):
                self.shape = (n, 2560)
                self.copied = []

            def __getitem__(self, sel):
                assert sel == slice(-16, None)
                view = Tensor(16)
                view.copied = self.copied
                return view

            def copy_(self, small):
                self.copied.append(small.shape)

            def new_zeros(self, shape):
                return Tensor(shape[0])

        calls = []

        def projection(x):
            calls.append(x.shape[0])
            return x, None

        def mlp(x):
            calls.append(x.shape[0])
            return x

        output = last_rows.shorten(projection, "projection")
        ff = last_rows.shorten(mlp, "mlp")
        with (
            patch.object(last_rows, "STATE", SimpleNamespace(pending=None)),
            patch.object(sys, "stdout", io.StringIO()),
        ):
            for mode, expected in (("full", 4096), ("tail", 16)):
                calls.clear()
                last_rows.STATE.pending = (27, mode, 4096, "projection")
                x = Tensor(4096)
                y, bias = output(x)
                self.assertIsNone(bias)
                z = ff(y)
                self.assertEqual(calls, [expected] * 2)
                self.assertIsNone(last_rows.STATE.pending)
                self.assertEqual(z.shape, x.shape)
                if mode == "tail":
                    self.assertEqual(z.copied, [(16, 2560)])
                self.assertIs(ff(x), x)
            last_rows.STATE.pending = (28, "tail", 4096, "projection")
            with self.assertRaises(RuntimeError):
                ff(Tensor(4096))
            with self.assertRaises(RuntimeError):
                output(Tensor(2048))

    def test_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rows.check"
            a = "1 tail projection 576 0.0 0.0"
            b = "1 tail mlp 576 0.0 0.0"
            record = {
                "serial": 1,
                "case": "test",
                "kind": "open",
                "size": 576,
                "input_tokens": 576,
                "reused": 0,
                "variant": "tail",
                "correct": True,
                "prefill_ms": 150,
                "visible_ms": 160,
                "hint_ms": 0.2,
            }
            for lines in (
                (a,),
                (b, a),
                (a, b.replace("576", "512")),
                (),
                (a, b.replace("0.0", "nan")),
            ):
                p.write_text("\n".join(lines))
                with self.assertRaises(ValueError):
                    list(rows_stats.receipts(p, [record]))
            p.write_text(f"{a}\n{b}")
            self.assertEqual(
                next(rows_stats.receipts(p, [record]))["used_rows_per_op"], 16
            )


class Thermals(unittest.TestCase):
    def test_host_waits(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "host-waits.txt"
            self.assertEqual(gpu_stats.host_holds(path), [])
            pair = "a hold 2026-12-31T21:23:29\na submit 2026-12-31T21:24:13 44.021\n"
            path.write_text(pair)
            self.assertEqual(gpu_stats.host_holds(path), [44.021])
            for bad in (
                pair.splitlines()[0],
                pair.replace("a submit", "b submit"),
                pair.replace("44.021", "41.002"),
            ):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    gpu_stats.host_holds(path)

    def test_ci_limits(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "quotas.csv"
            start = "2026-12-31T20:00:00"
            end = "2026-12-31T20:00:10"
            header = "start_utc,end_utc,quota_us,period_us,original_us,restored_us\n"
            good = f"{start},{end},60000,100000,max,max\n"
            self.assertEqual(gpu_stats.job_limits(path, start, end), [])
            path.write_text(header + good * 2)
            self.assertEqual(gpu_stats.job_limits(path, start, end), [10, 10])
            annotated = header.rstrip() + ",duration_note\n"
            instant = good.replace(end, start).rstrip() + ",under_one_second\n"
            path.write_text(annotated + instant)
            self.assertEqual(gpu_stats.job_limits(path, start, end), [0])
            path.write_text(annotated + good.rstrip() + ",under_one_second\n")
            with self.assertRaises(ValueError):
                gpu_stats.job_limits(path, start, end)
            for row in [
                good.replace("max,max", "max,60000"),
                good.replace("60000", "0"),
                good.replace(end, start),
                good.replace(end, "2026-12-31T20:01:40"),
            ]:
                path.write_text(header + row)
                with self.assertRaises(ValueError):
                    gpu_stats.job_limits(path, start, end)

    def test_count_runner_processes(self):
        with tempfile.TemporaryDirectory() as folder:
            proc = Path(folder)
            for key, label in (
                ("18", b"Runner.Worker"),
                ("19", b"Runner.Listener"),
                ("20", b"Runner.Worker"),
                ("200", b"Runner.Worker2"),
                ("201", b"\xff"),
                ("self", b"Runner.Worker"),
            ):
                (proc / key).mkdir()
                (proc / key / "comm").write_bytes(label + b"\n")
            (proc / "33").mkdir()  # Vanished between listing and lookup.
            self.assertEqual(shared_run.worker_count(proc), 2)

    def test_shared_samples(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "shared.csv"
            path.write_text(
                "sampled_at,workers,available_kib,load1\nA,0,8192,0.5\nB,2,7168,4.5\n"
            )
            watch = root / "watch.csv"
            watch.write_text("sampled_at,gpu_c\nA,66\nB,50\n")
            report = gpu_stats.shared_launch(path)
            self.assertEqual(
                (
                    report["with_runner"],
                    report["max_runners"],
                    report["min_available_mib"],
                ),
                (1, 2, 7),
            )
            watch.write_text("sampled_at,gpu_c\nA,66\nC,50\n")
            with self.assertRaises(ValueError):
                gpu_stats.shared_launch(path)

    def test_capture_uses_one_gate_per_request(self):
        with patch.dict(quiet.os.environ, {"RAKE_QUIET": "0"}):
            self.assertEqual(capture.hooks(Path(".")), [])
            for flag in ("RAKE_WAIT_FOR_BUILD", "RAKE_COOL_GAPS", "RAKE_QUIET"):
                with patch.dict(quiet.os.environ, {flag: "1"}):
                    start, filename = capture.hooks(Path("logs"))
                    self.assertTrue(Path(start).is_file())
                    self.assertEqual(Path(filename), Path("logs/holds.log"))
        order = []

        def record(server, case, value, *, key):
            order.append(("run", case))
            return server, value, key

        with patch.object(
            quiet,
            "before",
            side_effect=lambda case, log: order.append(("gate", case, log)),
        ):
            run = checked_trial.checked(record, Path("state"))
            self.assertEqual(run(5, "case", 10, key=12), (5, 10, 12))
        self.assertEqual(order, [("gate", "case", Path("state")), ("run", "case")])
        with (
            patch.object(quiet, "before", side_effect=TimeoutError),
            self.assertRaises(TimeoutError),
        ):
            run(5, "case", 10, key=12)
        self.assertEqual(len(order), 2)

    def test_energy_covers_entire_sessions(self):
        rows = {(r["schedule"], r["profile"]): r for r in gpu_stats.session_power()}
        for schedule, name, count in (
            ("switch", "focus-mixed", 48),
            ("switch", "pool88", 48),
            ("switch", "laststep", 48),
            ("rotated", "laststep", 16),
            ("growing", "room90", 34),
        ):
            row = rows[schedule, name]
            self.assertEqual(row["commands"], count)
            self.assertLess(row["client_s"], row["elapsed_s"])
            self.assertAlmostEqual(row["elapsed_s"], row["sampled_s"], delta=2)
            self.assertAlmostEqual(row["board_kj"], 3.6 * row["board_wh"], delta=0.001)
            self.assertAlmostEqual(
                row["board_wh"], (row["left_wh"] + row["right_wh"]) / 2, delta=0.0002
            )

    def test_board_interpolation(self):
        # First sec at 10 W, next two ramping to 30 W.
        points = [(0, 10), (1, 10), (3, 30)]
        self.assertEqual(board.integrate(points, 0, 3, 0), (50, 0))
        self.assertEqual(board.integrate(points, 0.5, 2.5), (40, 0))
        self.assertEqual(board.integrate(points, 1, 3), (48.75, 0.5))
        self.assertEqual(board.integrate(points, -1, 4, 0), (90, 2))
        for a, b in [(3, 2), (4, 6)]:
            with self.assertRaises(ValueError):
                board.integrate(points, a, b)

    def test_wall_clock_and_gaps(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "gaps.txt"
            path.write_text(
                "0 50 50 0 0.1 2\n1 50 50 0 0.1 3\nx 67 50 2 2.2 4\ny 51 51 0 0.1 8\n"
            )
            pauses = elapsed.read_checks(path, self.assertTrue)
            records = [
                {"case": "x", "start": 6.5, "end": 7.5, "e2e_ms": 1000, "hint_ms": 5},
                {"case": "y", "start": 8.2, "end": 8.7, "e2e_ms": 500, "hint_ms": 10},
            ]
            report = elapsed.measure(
                "worker",
                "edits",
                "all",
                records,
                pauses,
                lambda rows: 1.515,
                self.assertTrue,
            )
            self.assertEqual(report["elapsed_s"], 4.705)
            self.assertEqual(report["cooling_s"], 2.2)
            self.assertEqual(report["other_checks_s"], 0.1)
            self.assertEqual(report["remaining_s"], 0.89)
            with self.assertRaises(AssertionError):
                elapsed.measure(
                    "worker",
                    "edits",
                    "all",
                    records[::-1],
                    pauses,
                    lambda rows: 1.515,
                    self.assertTrue,
                )
            path.write_text(path.read_text().replace("67 50", "67 57"))
            with self.assertRaises(AssertionError):
                elapsed.read_checks(path, self.assertTrue)

    def test_between_request_cooling(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(quiet.os.environ, {"RAKE_COOL_GAPS": "1"}),
            patch.object(quiet, "gpu_temperature", side_effect=[66.9, 67, 58, 52]),
            patch.object(quiet, "k10temp", return_value=65),
            patch.object(quiet.time, "sleep") as sleep,
        ):
            log = Path(d) / "holds.log"
            quiet.before("cool", log)
            sleep.assert_not_called()
            quiet.before("hot", log)
            self.assertEqual(sleep.call_count, 2)
            rows = log.with_name("gaps.log").read_text().splitlines()
            self.assertEqual(
                [r.split()[:4] for r in rows],
                [["cool", "66.9", "66.9", "0"], ["hot", "67", "52", "2"]],
            )
            self.assertFalse(log.exists())

    def test_cooling_fails_closed(self):
        with (
            patch.object(quiet, "gpu_temperature", return_value=69),
            patch.object(quiet.time, "monotonic", side_effect=[5, 95]),
            self.assertRaises(TimeoutError),
        ):
            quiet.cooldown("hot", None)

    def test_wait_for_build_even_while_cool(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "hold"
            with (
                patch.dict(quiet.os.environ, {"RAKE_WAIT_FOR_BUILD": "1"}),
                patch.object(quiet, "k10temp", return_value=55),
                patch.object(
                    quiet,
                    "building",
                    side_effect=[
                        True,
                        True,
                        False,
                        True,
                        False,
                        False,
                        False,
                        False,
                        False,
                    ],
                ),
                patch.object(quiet.time, "sleep") as sleep,
            ):
                quiet.before("first", log)
                self.assertEqual(sleep.call_count, 7)
                quiet.before("second", log)
                self.assertEqual(sleep.call_count, 7)
                self.assertTrue(
                    all(x.startswith("first ") for x in log.read_text().splitlines())
                )

    @patch.dict(quiet.os.environ, {"RAKE_WAIT_FOR_BUILD": "0"})
    def test_wait_before_submission(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "pauses"
            with (
                patch.object(
                    quiet,
                    "k10temp",
                    side_effect=[78, 80, 81, 74, 73, 75, 74, 74, 73, 70],
                ),
                patch.object(quiet, "building", side_effect=[False, True]),
                patch.object(quiet.time, "sleep") as sleep,
            ):
                quiet.before("cool", log)
                quiet.before("solo", log)
                self.assertFalse(log.exists())
                quiet.before("hot", log)
                self.assertEqual(sleep.call_count, 7)
                self.assertEqual(
                    [x.split()[:2] for x in log.read_text().splitlines()],
                    [["hot", "hold"], ["hot", "submit"]],
                )
            with (
                patch.object(quiet, "k10temp", return_value=83),
                patch.object(quiet, "building", return_value=True),
                patch.object(quiet.time, "monotonic", side_effect=[1, 182]),
                self.assertRaises(TimeoutError),
            ):
                quiet.before("busy", log)

    cool = temperatures.Sample(53, 64, 42, 0, 20, "Not Active", "Not Active")

    def test_thresholds_and_sensor_failures(self):
        self.assertFalse(self.cool.reason())
        for mutation in (
            {"gpu": 82, "fan": 80},
            {"cpu": 90},
            {"disk": 70},
            {"gpu": 72},
            {"gpu": float("nan")},
            {"fan": -1},
            {"software": "Active"},
            {"hardware": "N/A"},
            {"power": float("inf")},
        ):
            self.assertTrue(self.cool._replace(**mutation).reason(), mutation)

    def test_multiple_readings(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for i, (name, values) in enumerate(
                [("k10temp", [74000, 76000]), ("nvme", [43000]), ("nvme", [46000])]
            ):
                node = root / f"hwmon{i}"
                node.mkdir()
                (node / "name").write_text(name)
                for j, temp in enumerate(values):
                    (node / f"temp{j + 1}_input").write_text(str(temp))
            line = "53, 0, 20, Not Active, Not Active\n"
            with patch("subprocess.check_output", return_value=line):
                self.assertEqual(
                    temperatures.read(root), self.cool._replace(cpu=76, disk=46)
                )
                (root / "hwmon0/temp1_input").write_text("-350")
                with self.assertRaises(ValueError):
                    temperatures.read(root)
                (root / "hwmon0/name").write_text("other")
                with self.assertRaises(ValueError):
                    temperatures.read(root)
            with (
                patch("subprocess.check_output", return_value=line * 2),
                self.assertRaises(ValueError),
            ):
                temperatures.read(root)

    def test_endpoint_or_heat_prevent_launch(self):
        with tempfile.TemporaryDirectory() as d, patch("subprocess.Popen") as launch:
            root = Path(d)
            (root / "chat9.sh").touch()
            with (
                patch.object(temperatures, "ROOT", root),
                patch.object(sys, "stderr", io.StringIO()),
            ):
                with (
                    patch.object(
                        temperatures, "read", return_value=self.cool._replace(cpu=91)
                    ),
                    self.assertRaises(RuntimeError),
                ):
                    temperatures.supervise("example", False)
                for name in ("../existing", "test;echo", ""):
                    with self.assertRaises(ValueError):
                        temperatures.supervise(name, False)
                (root / "example.pid").touch()
                with self.assertRaises(ValueError):
                    temperatures.supervise("example", False)
                launch.assert_not_called()

    def test_host_check_stops_between_gpu_reads(self):
        for reading in [(90.5, 46), (60, 70), OSError("sensor disappeared")]:
            with (
                tempfile.TemporaryDirectory() as d,
                patch.object(temperatures, "ROOT", Path(d)),
                patch.object(temperatures, "read", return_value=self.cool) as full,
                patch.object(temperatures, "host_temperatures", side_effect=[reading]),
                patch("subprocess.Popen") as launch,
                patch("os.killpg") as stop,
            ):
                (Path(d) / "chat9.sh").touch()
                child = launch.return_value
                child.pid = 321
                child.poll.return_value = None
                child.wait.side_effect = [
                    subprocess.TimeoutExpired("", temperatures.HOST_INTERVAL),
                    -15,
                ]
                with (
                    patch.object(sys, "stderr", io.StringIO()),
                    self.assertRaises(
                        OSError if isinstance(reading, OSError) else RuntimeError
                    ),
                ):
                    temperatures.supervise("example", False)
                full.assert_called_once()
                stop.assert_called_once_with(321, temperatures.signal.SIGTERM)

    def test_cutoff_stops_only_private_session(self):
        for reading, reason in (
            (self.cool._replace(cpu=91.75), RuntimeError),
            (OSError("sensor unavailable"), OSError),
        ):
            with (
                tempfile.TemporaryDirectory() as d,
                patch.object(temperatures, "ROOT", Path(d)),
                patch.object(temperatures, "read", side_effect=[self.cool, reading]),
                patch.object(
                    temperatures, "host_temperatures", return_value=(60, 45)
                ) as checks,
                patch.object(sys, "stderr", io.StringIO()),
                patch("subprocess.Popen") as launch,
                patch("os.killpg") as stop,
            ):
                (Path(d) / "chat9.sh").touch()
                child = launch.return_value
                child.pid = 123
                child.poll.return_value = None
                child.wait.side_effect = [
                    subprocess.TimeoutExpired("", temperatures.HOST_INTERVAL)
                    for _ in range(temperatures.GPU_TICKS)
                ] + [-15]
                with self.assertRaises(reason):
                    temperatures.supervise("example", False)
                self.assertEqual(checks.call_count, temperatures.GPU_TICKS - 1)
                launch.assert_called_once_with(
                    ["bash", "chat9.sh", "example"], cwd=Path(d), start_new_session=True
                )
                stop.assert_called_once_with(123, temperatures.signal.SIGTERM)


class Headlines(unittest.TestCase):
    def test_five_headlines(self):
        root = Path(__file__).resolve().parents[1]
        top = (root / "README.md").read_text().split("\n## ", 1)[0]
        data = [line for line in top.splitlines() if line.startswith("| [")]

        def only(sheet, **filters):
            with (root / sheet).open(newline="") as f:
                (row,) = (
                    r
                    for r in csv.DictReader(f)
                    if all(r[k] == str(v) for k, v in filters.items())
                )
            return row

        chat = only("rtx3060/qwen35/stride/combined.csv", set="daily", arm=4)
        edit = only("lookup/wide_aggregate.csv", setting="weighted@15")
        writing = only(
            "midrange/tables/overview/writing_rates.csv", profile="edge", input="all"
        )
        cold, reused = (
            only("midrange/tables/overview/main.csv", profile=name, tokens=65536)
            for name in ("reference", "edge")
        )
        preload = only(
            "midrange/tables/overview/typing_pairs.csv",
            size=65536,
            delay=38,
            turn="first",
        )
        expected = [
            f"{float(chat['tps']):.0f} tok/s",
            f"{float(edit['tps']):.0f} tok/s",
            f"{float(writing['tps']):.0f} tok/s",
            f"{float(cold['edit_ms']) / 1000:.2f} s → {float(reused['edit_ms']) / 1000:.2f} s",
            f"{float(preload['plain_text_ms']) / 1000:.2f} s → {preload['preload_text_ms']} ms",
        ]
        self.assertEqual([line.split("|")[2].strip(" *") for line in data], expected)
        self.assertIn("in-process", data[1])
        self.assertIn("after first text", data[2])
        self.assertIn(f"{preload['delay']} s", data[4])

    def test_paper_index(self):
        root = Path(__file__).resolve().parents[1]
        table = (
            (root / "README.md").read_text().split("\n## Papers\n")[1].split("\n## ")[0]
        )
        rows = [line for line in table.splitlines() if line.startswith("| ")][1:]
        titles = [
            line[4:].split(" · ", 1)
            for line in (root / "paper/README.md").read_text().splitlines()
            if line.startswith("### ")
        ]
        self.assertEqual(len(rows), 9)
        for row, (number, title), pdf in zip(
            rows, titles, sorted((root / "pdf").glob("*.pdf")), strict=True
        ):
            label, link, finding, pages = [s.strip() for s in row.split("|")[1:-1]]
            self.assertEqual(label, number)
            self.assertTrue(pdf.name.startswith(number + "-"))
            self.assertEqual(link, f"[{title}](pdf/{pdf.name})")
            self.assertTrue(finding.endswith("."))
            self.assertGreater(int(pages), 0)

    def test_front_page(self):
        root = Path(__file__).resolve().parent
        page = (root.parent / "README.md").read_text()

        def select(sheet, **where):
            with (root / "tables" / (sheet + ".csv")).open() as f:
                return [
                    x
                    for x in csv.DictReader(f)
                    if all(x[k] == v for k, v in where.items())
                ]

        def seconds(rows):
            return [f"{float(row['client_s']):.2f}" for row in rows]

        before, _, after = seconds(
            select("growing-chats/fixed_summary", section="returns")
        )
        self.assertIn(f"**{before} to {after} seconds**", page)
        before, after, _ = seconds(
            select("growing-chats/return_summary", sample="extra_switches")
        )
        self.assertIn(f"**{after} seconds instead of {before}**", page)
        pairs = select("growing-chats/return91_pairs")
        self.assertEqual(len(pairs), 40)
        self.assertTrue(
            all(row["same_reply"] == row["same_token_ids"] == "1" for row in pairs)
        )
        self.assertIn(f"All {len(pairs)} replies matched", page)
        (old,) = select("hardware/capacity", profile="return90")
        (new,) = select("hardware/capacity", profile="return91")
        change = int(new["peak_mib"]) - int(old["peak_mib"])
        self.assertIn(f"rose by {change} MiB", page)
        self.assertIn(f"{new['min_free_mib']} MiB", page)
        self.assertIn("explorer/returns.svg", page)

    def test_file_clients(self):
        root = Path(__file__).resolve().parent
        summary = (root.parent / "RESULTS.md").read_text()

        def rows(sheet):
            with (root / "tables" / f"{sheet}.csv").open() as f:
                return list(csv.DictReader(f))

        def only(table, **matches):
            (result,) = [r for r in table if all(r[k] == v for k, v in matches.items())]
            return result

        from results import DATA, load, total

        timings = rows("overview/runs")
        for arm in profile_builder.CLIENTS.values():
            for suite, count in [("rotation", "8"), ("source", "27")]:
                result = only(timings, profile=arm, suite=suite)
                self.assertEqual(result["passed"], count)
                self.assertEqual(result["requests"], count)
                exact_seconds = total(load(DATA / arm, suite))
                self.assertIn(f"{exact_seconds:.2f}", summary)
            writing = only(rows("overview/writing_rates"), profile=arm, input="all")
            self.assertEqual(writing["tasks"], "36")
            self.assertIn(f"{float(writing['tps']):.1f} tokens/s", summary)
            measured = [x for x in load(DATA / arm, "confirm") if x["expected"] is None]
            self.assertIn(f"{total(measured):.2f} seconds", summary)
            edits = only(rows("function-edits/practice"), profile=arm, size="all")
            self.assertEqual(edits["edits"], "72")
            practice_link = "(midrange/tables/function-edits/practice.csv)"
            self.assertIn(edits["code"], summary.split(practice_link)[1].split(".")[0])

        visits = [
            r
            for r in rows("file-rotation/rotation")
            if r["profile"] == profile_builder.CLIENTS["focus8"]
            and float(r["reused"]) > 0
        ]
        self.assertEqual(len(visits), 5)
        waits = [float(r["visible_ms"]) for r in visits]
        self.assertIn(f"{min(waits):.0f} to {max(waits):.0f} ms", summary)

    def test_served_configuration(self):
        root = Path(__file__).resolve().parent
        with (root / "tables/overview/main.csv").open() as stream:
            results = {
                (r["profile"], int(r["tokens"])): r for r in csv.DictReader(stream)
            }
        summary = (root.parent / "RESULTS.md").read_text()
        article = (root / "README.md").read_text()

        def number(row, key):
            return float(row[key])

        def elapsed(row, key):
            return f"{number(row, key) / 1000:.2f} s"

        def line(*parts):
            return "| " + " | ".join(parts) + " |"

        for n in within.SIZES:
            focus = results[profile_builder.CLIENTS["focus"], n]
            original, dense = [results[arm, n] for arm in ("reference", "dense")]
            head = (
                f"{n:,}",
                elapsed(focus, "fresh_ms"),
                f"{number(focus, 'follow_ms'):.0f} ms",
            )
            edit = elapsed(focus, "edit_ms")
            speed = number(focus, "writing_tps")
            self.assertIn(
                line(
                    *head,
                    elapsed(original, "edit_ms"),
                    elapsed(dense, "edit_ms"),
                    f"**{edit}**",
                    f"{speed:.0f} tok/s",
                ),
                summary.splitlines(),
            )
            self.assertIn(
                line(
                    *head,
                    edit,
                    f"{number(focus, 'restore_ms'):.0f} ms",
                    f"{speed:.1f}",
                    f"{number(focus, 'copy_tps'):.1f}",
                ),
                article.splitlines(),
            )
            self.assertEqual(focus["checked"], focus["passed"])
            self.assertEqual(focus["checked"], "7")


class Package(unittest.TestCase):
    def test_history_command(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "focus"
            profile_builder.assemble(root, **profile_builder.PROFILES["focus"])
            orig = (root / "ask9.py").read_bytes()
            self.assertEqual(
                turn_client.prepare(root),
                "70a459d927341655b40e5d8cfd57df5a1114d72b35a769b10df8acafbdf49384",
            )
            self.assertEqual((root / "ask9.py").read_bytes(), orig)
            with self.assertRaises(FileExistsError):
                turn_client.prepare(root)
            script = root / "ask_history.py"
            tree = ast.parse(script.read_bytes())
            fn = next(
                node
                for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "history"
            )
            opts = SimpleNamespace(retain_header=True)
            env = {"args": opts, "sys": sys}
            # Only the history helper from the byte-verified local client above.
            exec(  # noqa: S102
                compile(ast.Module(body=[fn], type_ignores=[]), str(script), "exec"),
                env,
            )
            history = env["history"]
            src = [
                {"role": "user", "content": "abc"},
                {"role": "assistant", "content": "One."},
                {"role": "user", "content": "DEF"},
                {"role": "assistant", "content": "Two."},
                {"role": "user", "content": "Last."},
            ]
            snapshot = json.dumps(src)
            saved = history(src)
            self.assertEqual(saved[::2], src[::2])
            self.assertEqual(
                saved[1::2],
                [turn_trial.continuation(t["content"], True) for t in src[1::2]],
            )
            self.assertEqual(saved, history(src))
            self.assertEqual(json.dumps(src), snapshot)
            with patch.object(sys, "stderr", io.StringIO()):
                for s in (
                    "",
                    "<think>",
                    "</think>",
                    "<|im_start|>",
                    "<|im_end|>",
                    "<tool_call>",
                    "</tool_call>",
                ):
                    marked = [*src, {"role": "assistant", "content": s}]
                    self.assertIs(history(marked), marked)
            opts.retain_header = False
            self.assertIs(history(src), src)
            for cli in ([], ["--chat", "--quick"], ["--chat", "--edit", "x"]):
                p = subprocess.run(
                    [
                        sys.executable,
                        "-SB",
                        str(script),
                        "local",
                        "--retain-header",
                        *cli,
                    ],
                    text=True,
                    capture_output=True,
                    check=False,
                    timeout=10,
                )
                self.assertEqual(p.returncode, 2)
                self.assertIn("--retain-header requires", p.stderr)
            (root / "ask9.py").write_text("wrong")
            with self.assertRaises(ValueError):
                turn_client.prepare(root)

    def test_terminal_schedule(self):
        tasks = list(edit_cases.cases())
        self.assertEqual(len({r["sha256"] for r in tasks}), 12)
        old = json.loads(
            (profile_builder.HERE.parent / "lookup/tasks.json").read_text()
        )
        self.assertFalse({x["sha256"] for x in tasks} & {x["sha256"] for x in old})
        for n in try_edit.SIZES:
            plan = list(try_edit.plan(n, tasks))
            self.assertEqual(len(plan), 26)
            for first, second in zip(plan[2::2], plan[3::2], strict=True):
                self.assertEqual(first[0], second[0])
                self.assertNotEqual(first[2], second[2])
                self.assertNotEqual(first[3], second[3])
            for i, j in itertools.product((0, 1), repeat=2):
                self.assertEqual(
                    sum((r[1], r[2], r[3]) == (i, j, "source") for r in plan[2:]), 3
                )
        sample = try_edit.result(
            "32,937 input tokens, 32,768 reused. 132 ms to first reported token. 144 ms to first text, 100.8 tokens/s while streaming, 210 tokens in 2.2 s (95.5 tokens/s including initial delay), finish stop",
            "def f(): pass\n",
        )
        self.assertEqual(
            (
                sample["input"],
                sample["reused"],
                sample["first_token_ms"],
                sample["output"],
            ),
            (32937, 32768, 132, 210),
        )
        with self.assertRaises(ValueError):
            try_edit.result("incomplete", "")

    def test_edit_client(self):
        with tempfile.TemporaryDirectory() as d:
            root, server = Path(d) / "focus-edit", Path(d) / "backoff"
            profile_builder.assemble(root, **profile_builder.PROFILES[root.name])
            profile_builder.assemble(
                server, recorded="backoff", **profile_builder.PROFILES["backoff"]
            )

            def files(base):
                return {
                    path.relative_to(base): path.read_bytes()
                    for path in (base / "swift").rglob("*")
                    if path.is_file()
                }

            self.assertEqual(files(root), files(server))
            self.assertIn(b'["source_drafts"]=True', (root / "serve.sh").read_bytes())
            self.assertIn("RAKE_YIELD_TO_BUILD", (root / "temperatures.py").read_text())
            self.assertIn("GPU reading of 80°C", (root / "README.md").read_text())
            sample = root / "samples/project-32768.txt"
            self.assertEqual(
                sample.read_text(),
                source_trials.archive(32768, source_trials.collect()),
            )
            cmd = [
                sys.executable,
                "-SB",
                str(root / "ask9.py"),
                "demo",
                "--source-drafts",
            ]
            for flags in (
                [],
                ["--edit", "fix"],
                ["--context", str(sample), "--edit", "fix", "--temperature", "0.5"],
                ["--context", str(sample), "--edit", "fix", "--drafts", "4"],
            ):
                response = subprocess.run(
                    cmd + flags,
                    cwd=root,
                    input="",
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(response.returncode, 2)
                self.assertIn("error: --source-drafts", response.stderr)
            manifest = profile_builder.HERE / "data" / root.name / "manifest.txt"
            if manifest.exists():
                self.assertEqual(
                    manifest.read_text().strip(),
                    hashlib.sha256((root / "SHA256SUMS").read_bytes()).hexdigest()
                    + "  SHA256SUMS",
                )

    def test_fast_package_and_width_selection(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "focus-fast"
            profile_builder.assemble(root, **profile_builder.PROFILES[root.name])
            recorded = json.loads(
                (profile_builder.HERE / "snapshots/manifests.json").read_bytes()
            )[root.name]
            manifest = root / "SHA256SUMS"
            self.assertEqual(
                hashlib.sha256(manifest.read_bytes()).hexdigest(), recorded
            )
            for line in manifest.read_text().splitlines():
                expected, name = line.split("  ")
                self.assertEqual(
                    hashlib.sha256((root / name).read_bytes()).hexdigest(),
                    expected,
                    name,
                )
            cmd = [sys.executable, "-SB", "ask9.py", "demo"]
            ctx = ["--context", "samples/project-32768.txt", "--edit", "fix"]
            for flags, reason in [
                (["--drafts", "13"], "with --source-drafts"),
                (["--source-drafts", "--drafts", "6"], "seven or thirteen"),
                (["--source-drafts", "--temperature", "0.3"], "temperature zero"),
                (["--quick"], "normal verification"),
            ]:
                response = subprocess.run(
                    cmd + ctx + flags,
                    cwd=root,
                    input="def status(): return True",
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(response.returncode, 2)
                self.assertIn(reason, response.stderr)
            plugin = root / "swift/rake_swift"
            choose = runpy.run_path(str(plugin / "backoff.py"))["choose"]
            for width in (7, 13):
                for advance in (2, 3):
                    req = SimpleNamespace(
                        sampling_params=SimpleNamespace(
                            temperature=0, extra_args={"rake_proposal": "source"}
                        ),
                        num_prompt_tokens=65536,
                        num_output_tokens=1,
                    )
                    for _ in range(12):
                        self.assertEqual(choose(req, width), width)
                        req.num_output_tokens += advance
                    self.assertEqual(choose(req, width), 6 if advance == 2 else width)
                    req.num_output_tokens += width
                    self.assertEqual(choose(req, width), 6 if advance == 2 else width)
            self.assertEqual(choose(req, 6), 6)

    def test_begin_client(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "focus-edit"
            profile_builder.assemble(folder, **profile_builder.PROFILES["focus-edit"])
            original = (folder / "ask9.py").read_bytes()
            digest = begin_client.prepare(folder)
            self.assertEqual(
                digest,
                "628139e3503c587dab0817f832360b69fdf1a911f2ae145b2e0ccb0d8184528f",
            )
            self.assertEqual(
                begin_client.prepare(folder, name_only=True),
                "476d94a57146e4ddf1c01cfa3581f296f9de4043d481b370fe7639159c5d937b",
            )
            shorter = (folder / "ask_name.py").read_text()
            self.assertIn("opening = prefix[0][:-1].rstrip()", shorter)
            self.assertNotIn("and opening parenthesis", shorter)
            script = frame_trial.script((folder / "ask_begin.py").read_text())
            self.assertEqual(
                hashlib.sha256(script.encode()).hexdigest(),
                "e2867c35347d0334036a0b9c3453bac75f9cc24643ae256a3b1a1c81dee344a9",
            )
            self.assertEqual(original, (folder / "ask9.py").read_bytes())
            with self.assertRaises(FileExistsError):
                begin_client.prepare(folder)
            for code in (
                "x=5",
                "@decorator\ndef f():pass",
                "def a():pass\ndef b():pass",
                "def f(x",
            ):
                p = subprocess.run(
                    [
                        sys.executable,
                        "-SB",
                        str(folder / "ask_begin.py"),
                        "local",
                        "--begin-function",
                        "--edit",
                        "Change the period.",
                        "--context",
                        str(folder / "samples/project-32768.txt"),
                    ],
                    input=code,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(p.returncode, 2)
                self.assertIn("undecorated", p.stderr)

    def test_during_client(self):
        with tempfile.TemporaryDirectory() as d:
            root, worker = Path(d) / "projects-during", Path(d) / "during"
            profile_builder.assemble(root, **profile_builder.PROFILES[root.name])
            profile_builder.assemble(worker, **profile_builder.PROFILES[worker.name])

            def files(folder):
                return {
                    file.relative_to(folder): file.read_bytes()
                    for file in (folder / "swift").rglob("*")
                    if file.is_file()
                }

            self.assertEqual(files(root), files(worker))
            for script in ("ask9.py", "try_projects.py"):
                self.assertIn('"during"', (root / script).read_text())
            self.assertIn('default="tail"', (root / "try_projects.py").read_text())
            self.assertIn('args.checkpoints or "tail"', (root / "ask9.py").read_text())
            manifest = profile_builder.HERE / "data" / root.name / "manifest.txt"
            if manifest.is_file():
                self.assertEqual(
                    manifest.read_text().strip(),
                    hashlib.sha256((root / "SHA256SUMS").read_bytes()).hexdigest()
                    + "  SHA256SUMS",
                )

    def test_projects_client(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "projects"
            profile_builder.assemble(root, **profile_builder.PROFILES["projects"])
            isolated = Path(d) / "isolated"
            profile_builder.assemble(
                isolated, recorded="isolated", **profile_builder.PROFILES["isolated"]
            )
            for file in (root / "swift").rglob("*"):
                if file.is_file():
                    self.assertEqual(
                        file.read_bytes(),
                        (isolated / file.relative_to(root)).read_bytes(),
                    )
            self.assertEqual(
                (root / "serve.sh").read_text(),
                (isolated / "serve.sh").read_text().replace("[2,3,4,6,7,8]", "[2,3,4]"),
            )
            samples = {
                n: json.loads((root / "samples" / f"{n}.json").read_text())
                for n in try_projects.SIZES
            }
            visits = list(try_projects.visits(samples))
            self.assertEqual(visits, client_trials.fixtures())
            for trial in client_trials.RUNS:
                manifest = profile_builder.HERE / "data" / trial / "manifest.txt"
                if manifest.is_file():
                    self.assertEqual(
                        manifest.read_text().strip(),
                        hashlib.sha256((root / "SHA256SUMS").read_bytes()).hexdigest()
                        + "  SHA256SUMS",
                    )
            self.assertEqual(len(visits), 9)
            self.assertEqual(
                visits[:3],
                [(n, "open", doc, q, a) for n, step, doc, q, a in visits[-3:]],
            )
            self.assertEqual(len({doc[:100] for _, _, doc, _, _ in visits}), 3)
            spec = importlib.util.spec_from_file_location(
                "trial_guard", root / "temperatures.py"
            )
            guard = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(guard)
            sample = guard.Sample(50, 62, 37, 34, 21, "Not Active", "Not Active")
            with (
                patch.object(guard, "read", return_value=sample),
                patch.dict(guard.os.environ, {"RAKE_YIELD_TO_BUILD": "1"}),
                patch("quiet.building", side_effect=[False, True]) as active,
            ):
                guard.poll(show=False)
                with self.assertRaisesRegex(RuntimeError, "build worker"):
                    guard.poll(show=False)
                guard.os.environ["RAKE_YIELD_TO_BUILD"] = "0"
                guard.poll(show=False)
                self.assertEqual(active.call_count, 2)
            for _, _, doc, _, answer in visits:
                self.assertEqual(doc.count(answer), 1)
            config = {
                "key": "mock",
                "port": 1,
                "runtime": "test",
                "context_window": 131072,
                "draft_lengths": [2, 3, 4],
            }
            endpoint = root / "run.local"
            endpoint.write_text(json.dumps(config))
            endpoint.chmod(0o600)
            (root / "run.pid").write_text("1")
            ready = SimpleNamespace(wait=lambda *a: None, options=lambda *a, **k: {})
            doc = root / "text"
            doc.write_text("Project log")
            for cli, want in [
                ([], "tail"),
                (["--checkpoints", "spread"], "spread"),
                (["--checkpoints", "ends"], None),
            ]:
                with (
                    patch.dict(sys.modules, {"ready9": ready}),
                    patch.object(sys, "path", [str(root), *sys.path]),
                    patch.object(
                        sys, "argv", ["ask9.py", "run", "--context", str(doc), *cli]
                    ),
                    patch.object(sys, "stdin", io.StringIO("hello")),
                    patch.object(sys, "stderr", io.StringIO()),
                    patch.object(sys, "stdout", io.StringIO()),
                    patch("dialog.suffix_length", return_value=11),
                    patch("http.client.HTTPConnection") as conn,
                ):
                    conn.return_value.request.side_effect = RuntimeError("captured")
                    with self.assertRaisesRegex(RuntimeError, "captured"):
                        runpy.run_path(str(root / "ask9.py"))
                    body = json.loads(conn.return_value.request.call_args.args[2])
                    flags = body["vllm_xargs"]
                    self.assertEqual(flags.get("rake_anchors"), want)
                    self.assertNotIn("rake_keep_two", flags)
                    self.assertEqual(flags["rake_steps"], 4)
                    self.assertEqual(flags["rake_suffix"], 11)
                    self.assertTrue(body["chat_template_kwargs"]["rake_cache_text"])
            for args in (["--drafts", "6"], ["--quick"], ["--checkpoints", "spread"]):
                p = subprocess.run(
                    [sys.executable, "-SB", str(root / "ask9.py"), "demo", *args],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(p.returncode, 2)
            actual = try_projects.result(
                "65,538 input tokens, 61,632 reused\n80 ms to first text, 90.0 tokens/s while streaming, 7 tokens in 0.130 s (53.9 tokens/s including initial delay), finish stop",
                "123456\n",
            )
            self.assertEqual(
                actual,
                {
                    "input": 65538,
                    "reused": 61632,
                    "first_text_ms": 80,
                    "client_s": 0.13,
                    "output": 7,
                    "reply": "123456",
                    "finish": "stop",
                },
            )
            with self.assertRaises(ValueError):
                try_projects.result("no complete response", "")

    def test_three_file_measurements(self):
        from report import require

        visits = client_trials.fixtures()
        observations = []
        for i, (name, step, doc, query, expected) in enumerate(visits):
            observations.append(
                {
                    "file": name,
                    "step": step,
                    "policy": "tail",
                    "expected": expected,
                    "sha256": hashlib.sha256((doc + "\n" + query).encode()).hexdigest(),
                    "reply": expected,
                    "input": try_projects.SIZES[i % 3],
                    "output": 7,
                    "reused": 0 if i < 3 else 576,
                    "finish": "stop",
                    "first_text_ms": 90,
                    "checks_s": 0.08,
                    "client_s": 0.145,
                    "command_s": 0.182,
                }
            )
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "test.jsonl"

            def replay(i, **changes):
                entries = observations.copy()
                entries[i] = {**entries[i], **changes}
                f.write_text("".join(json.dumps(row) + "\n" for row in entries))
                return list(client_trials.check(f, "tail", visits, require))

            self.assertEqual(sum(r["correct"] for r in replay(1)), 9)
            self.assertEqual(replay(7, reply="other")[7]["correct"], 0)
            self.assertEqual(replay(3, finish="length")[3]["correct"], 0)
            for i, update in (
                (0, {"reused": 576}),
                (4, {"input": 49_153}),
                (7, {"sha256": ""}),
                (5, {"step": "open"}),
                (8, {"command_s": 0.07}),
                (1, {"first_text_ms": 501}),
                (4, {"expected": "0"}),
            ):
                with self.subTest(change=update), self.assertRaises(ValueError):
                    replay(i, **update)

    def test_timing_includes_setup_and_keeps_stream_rate_separate(self):
        # The first token is blank and precedes the first visible token.
        def chunk(count, text, end=None):
            event = {
                "usage": {"completion_tokens": count, "prompt_tokens": 30},
                "choices": [{"delta": {"content": text}, "finish_reason": end}],
            }
            return b"data: " + json.dumps(event).encode() + b"\n"

        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "focus"
            profile_builder.assemble(root, **profile_builder.PROFILES["focus"])
            config = {
                "key": "mock",
                "port": 1,
                "runtime": "test",
                "context_window": 131072,
            }
            endpoint = root / "run.local"
            endpoint.write_text(json.dumps(config))
            endpoint.chmod(0o600)
            (root / "run.pid").write_text("1")
            ready = SimpleNamespace(wait=lambda *a: None, options=lambda *a, **k: {})
            with (
                patch.dict(sys.modules, {"ready9": ready}),
                patch.object(sys, "path", [str(root), *sys.path]),
                patch.object(sys, "argv", ["ask9.py", "run", "--gaps"]),
                patch.object(sys, "stdin", io.StringIO("hello")),
                patch.object(sys, "stderr", io.StringIO()) as report,
                patch.object(sys, "stdout", io.StringIO()) as out,
                patch("http.client.HTTPConnection") as connect,
                patch("time.perf_counter", side_effect=[0, 0.041, 0.073, 0.093, 0.10]),
            ):
                response = connect.return_value.getresponse.return_value
                response.status = 200
                response.__iter__.return_value = [
                    chunk(1, " "),
                    chunk(3, "Yes.", "stop"),
                    b"data: [DONE]\n",
                ]
                runpy.run_path(str(root / "ask9.py"))
            log = report.getvalue()
            self.assertEqual(out.getvalue(), " Yes.\n")
            for text in (
                "Client setup took 41 ms",
                "73 ms to first reported token",
                "93 ms to first text",
                "100.0 tokens/s while streaming",
                "3 tokens in 0.100 s",
                "30.0 tokens/s including initial delay",
            ):
                self.assertIn(text, log)

    def test_client_packages_use_measured_server(self):
        # The file reader and samples should not change any server code.
        with tempfile.TemporaryDirectory() as d:
            for app, arm in profile_builder.CLIENTS.items():
                reference, shipping = Path(d) / arm, Path(d) / app
                for folder, name in ((reference, arm), (shipping, app)):
                    profile_builder.assemble(folder, **profile_builder.PROFILES[name])

                def service(folder):
                    return {
                        p.relative_to(folder): p.read_bytes()
                        for p in folder.rglob("*")
                        if p.is_file()
                        and (
                            p.relative_to(folder).parts[0] == "swift"
                            or p.name in ("chat9.sh", "serve.sh", "stop.sh")
                        )
                    }

                original = service(reference)
                self.assertIn(Path("swift/rake_swift/page_copy.py"), original)
                self.assertEqual(original, service(shipping))
                self.assertNotIn(Path("swift/rake_swift/copy_toggle.py"), original)
                for row in (shipping / "SHA256SUMS").read_text().splitlines():
                    digest, path = row.split("  ", 1)
                    self.assertEqual(
                        hashlib.sha256((shipping / path).read_bytes()).hexdigest(),
                        digest,
                    )

    def test_alternatives(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("edge", "edge8", "int8"):
                dest = Path(d) / name
                profile_builder.assemble(dest, **profile_builder.PROFILES[name])
                plugin = dest / "swift/rake_swift"
                for p in plugin.glob("*.py"):
                    ast.parse(p.read_text())
                launch = (dest / "swift/launch.sh").read_text()
                self.assertEqual("int8_per_token_head" in launch, name != "edge")
                boundary = plugin / "file_end.py"
                self.assertEqual(boundary.is_file(), name.startswith("edge"))
                if name.startswith("edge"):
                    expected = 576 if name == "edge" else 1152
                    self.assertEqual(boundary.read_text().count(str(expected)), 6)
                    self.assertIn(
                        "unit(self, request, args),",
                        (plugin / "junction.py").read_text(),
                    )
                if name != "edge":
                    self.assertIn("PAGE = 1152", (plugin / "recent.py").read_text())
                    self.assertIn("LIMIT = 131072", (plugin / "unpack.py").read_text())

    def test_optional_cache(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "focus8"
            profile_builder.assemble(root, **profile_builder.PROFILES["focus8"])
            launch = (root / "swift/launch.sh").read_text()
            self.assertIn("--kv-cache-dtype int8_per_token_head", launch)
            self.assertIn("--max-model-len 131072", (root / "serve.sh").read_text())
            self.assertIn("reload_file()", (root / "ask9.py").read_text())
            self.assertIn(
                "The attention cache is INT8", (root / "README.md").read_text()
            )
            self.assertIn("~/qwen35/focus8", (root / "README.md").read_text())
            self.assertIn("Experimental 8-bit", (root / "chat9.sh").read_text())

    def test_launcher(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "focus"
            opts = profile_builder.PROFILES["focus"]
            profile_builder.assemble(root, **opts)
            with self.assertRaises(FileExistsError):
                profile_builder.assemble(root, **opts)
            launch = (root / "swift/launch.sh").read_text()
            self.assertIn("--prefix-cache-retention-interval None", launch)
            spec = json.loads(launch.split("spec='")[1].split("'")[0])
            self.assertEqual(spec["rejection_sample_method"], "block")
            supported = [x[2] for x in spec["num_speculative_tokens_per_batch_size"]]
            self.assertEqual(sorted(supported), [2, 3, 4, 6, 7, 8])
            self.assertIn("--max-model-len 131072", (root / "serve.sh").read_text())
            self.assertNotIn("--kv-cache-dtype", launch)
            self.assertIn("reload_file()", (root / "ask9.py").read_text())
            self.assertIn("--bare-function", (root / "ask9.py").read_text())
            self.assertIn("--no-text-cache", (root / "ask9.py").read_text())
            self.assertIn(
                "if session.prefix and not args.no_text_cache:",
                (root / "ask9.py").read_text(),
            )
            self.assertIn(
                'arrange(session.prefix, prompt, "separate")',
                (root / "ask9.py").read_text(),
            )
            self.assertTrue((root / "target.py").is_file())
            self.assertTrue((root / "try_file.py").is_file())
            for size in (32768, 49152, 65536):
                raw = (root / "samples" / f"{size}.json").read_text()
                self.assertEqual(
                    try_file.unpack(json.loads(raw)), check_client.fixture(size)
                )
            package = root / "swift/rake_swift"
            self.assertFalse((package / "copy_toggle.py").exists())
            self.assertIn("page_copy.register()", (package / "__init__.py").read_text())
            self.assertIn("recent.register()", (package / "__init__.py").read_text())
            self.assertIn(
                "text_blocks.register()", (package / "__init__.py").read_text()
            )
            self.assertIn("from .followup import", (package / "mixed.py").read_text())
            self.assertIn("from .staged import", (package / "mixed.py").read_text())
            self.assertFalse((package / "admission.py").exists())
            self.assertTrue((package / "recent.py").is_file())
            self.assertTrue((package / "staged.py").is_file())
            self.assertIn(
                "rake_swift.wide.WideBackend",
                (root / "swift/rake_swift/__init__.py").read_text(),
            )
            listing = (root / "SHA256SUMS").read_text().splitlines()
            names = set()
            for line in listing:
                checksum, name = line.split("  ", 1)
                path = root / name
                self.assertEqual(
                    hashlib.sha256(path.read_bytes()).hexdigest(), checksum
                )
                self.assertTrue(path.resolve().is_relative_to(root.resolve()))
                self.assertFalse(path.is_symlink())
                names.add(name)
                if path.suffix == ".py":
                    ast.parse(path.read_text())
                if path.suffix == ".sh":
                    subprocess.run(["bash", "-n", str(path)], check=True)
            self.assertEqual(
                names | {"SHA256SUMS"},
                {str(f.relative_to(root)) for f in root.rglob("*") if f.is_file()},
            )
            help_text = subprocess.check_output(
                [sys.executable, "-SB", str(root / "ask9.py"), "--help"], text=True
            )
            self.assertIn(":reload", help_text)
            self.assertIn("--context", help_text)


if __name__ == "__main__":
    unittest.main()
