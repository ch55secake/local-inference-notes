"""Network-free tests of byte accounting and the header-only request guard."""

import json
import unittest
from unittest.mock import MagicMock, patch

import payload


class Headers(unittest.TestCase):
    def test_exact_partition(self):
        raw = {
            "model.layers.0.a": {"data_offsets": [16, 32]},
            "visual.a": {"data_offsets": [0, 16]},
            "__metadata__": {"format": "pt"},
            "model.language_model.layers.2.ple.a": {"data_offsets": [32, 56]},
        }
        counts = {"text": 1, "vision": 1, "ple": 1}
        self.assertEqual(
            payload.classify(json.dumps(raw), 56, counts),
            {"text": 16, "vision": 16, "ple": 24},
        )
        with self.assertRaises(ValueError):
            payload.classify(json.dumps(raw), 56, {"text": 3})
        for offset in (15, 17, -1):
            raw["model.layers.0.a"]["data_offsets"][0] = offset
            with self.assertRaises(ValueError):
                payload.classify(json.dumps(raw), 56, counts)

    @patch("urllib.request.urlopen")
    def test_ignore_server_that_sends_more(self, open_url):
        reply = open_url.return_value.__enter__.return_value
        for code, content in [
            (200, "bytes 0-7/100"),
            (206, "bytes 0-9/100"),
            (206, "bytes 0-7/150"),
        ]:
            reply.status = code
            reply.headers = {"Content-Range": content}
            with self.assertRaises(ValueError):
                payload.metadata_range("https://example.org/test", 100, 0, 7)
            reply.read.assert_not_called()

    @patch("urllib.request.urlopen")
    def test_count_only_reads_eight_bytes(self, open_url):
        reply = open_url.return_value.__enter__.return_value
        reply.status = 206
        reply.headers = {"Content-Range": "bytes 0-7/100"}
        reply.read = MagicMock(return_value=(32).to_bytes(8, "little"))
        _, result = payload.inspect(
            "https://example.org/",
            "model.safetensors",
            {"bytes": 100, "parts": {"text": 1}},
        )
        self.assertEqual(result, {"header": 40, "parts": {"text": 60}})
        reply.read.assert_called_once_with(8)
        req = open_url.call_args.args[0]
        self.assertEqual(req.get_header("Range"), "bytes=0-7")

    @patch("urllib.request.urlopen")
    def test_mixed_reads_only_declared_header(self, open_url):
        seen = []
        raw = json.dumps(
            {
                "model.layers.0.a": {"data_offsets": [0, 3]},
                "mtp.a": {"data_offsets": [3, 4]},
            }
        ).encode()
        n = len(raw)

        def fetch(request, timeout):
            seen.append(request.get_header("Range"))
            ranges = {"bytes=0-7": n.to_bytes(8, "little"), f"bytes=8-{7 + n}": raw}
            result = MagicMock()
            header = result.__enter__.return_value
            header.status = 206
            header.headers = {
                "Content-Range": seen[-1].replace("=", " ") + f"/{12 + n}"
            }
            header.read.return_value = ranges[seen[-1]]
            return result

        open_url.side_effect = fetch
        _, result = payload.inspect(
            "https://example.org/",
            "model.safetensors",
            {"bytes": 12 + n, "parts": {"text": 1, "mtp": 1}},
        )
        self.assertEqual(result["parts"], {"text": 3, "mtp": 1})
        self.assertEqual(seen, ["bytes=0-7", f"bytes=8-{7 + n}"])
