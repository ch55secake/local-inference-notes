"""Offline tests of the timing analysis and the text shown by the viewer."""

import json
import tempfile
import unittest
from pathlib import Path

from disk import delta
from review import disk_report, generated, seconds, stream
from run import repeated
from viewer import segments


class ReviewTests(unittest.TestCase):
    def test_stream_and_total_differ(self):
        rows = [
            {"chunks": [(20, 1), (60, 11)], "e2e_ms": 80, "generated": 11},
            {"chunks": [(40, 2), (100, 32)], "e2e_ms": 120, "generated": 32},
        ]
        self.assertEqual(stream(rows), 400)
        self.assertEqual(generated(rows) / seconds(rows), 215)

    def test_repeated_spans(self):
        phrase = "One two three four five six seven eight nine ten eleven twelve"
        self.assertEqual(repeated(phrase), (0, 1))
        self.assertEqual(segments(phrase), [phrase])
        text = phrase + "! " + phrase.upper() + "."
        self.assertEqual(repeated(text), (round(1 / 13, 5), 2))
        self.assertEqual(segments(text), [phrase + "! ", phrase.upper(), "."])
        run = "One " * 100
        self.assertEqual("".join(segments(run)), run)
        self.assertEqual(len(segments(run)), 3)

    def test_device_stats(self):
        base = [100, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0]
        first = [102, 2, 0, 2048, 400, 1, 0, 4096, 200, 0, 1000, 2000]
        second = [105, 6, 0, 8192, 600, 1, 0, 4096, 200, 1, 4000, 6000]
        one, two = delta(base, first), delta(first, second)
        self.assertEqual(one["read_mib_sec"], 0.5)
        self.assertEqual(one["write_mib_sec"], 1)
        self.assertEqual(one["busy_pct"], 50)
        self.assertEqual(one["read_ms"], 200)
        self.assertIsNone(two["write_ms"])
        with self.assertRaises(ValueError):
            delta(first, base)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "testdisk.report"
            path.write_text("\n".join(map(json.dumps, [one, two])))
            result = disk_report(path, [{"api": {"born": 5}, "mono": 6, "t": 101}])
        self.assertEqual(result["observed_s"], 5)
        self.assertEqual(result["first_offset_s"], 0)
        self.assertEqual(result["read_ms"], 100)
        self.assertEqual(result["write_ms"], 200)
        self.assertEqual(result["busy_pct"], 80)
        self.assertEqual(result["read_mib_sec"], 0.8)
        self.assertEqual(result["write_mib_sec"], 0.4)


if __name__ == "__main__":
    unittest.main()
