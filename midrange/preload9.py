"""Overlap a file read with typing in one foreground Focus chat."""

import http.client
import json
import socket
import threading
import time


class Preload:
    """Serialize the one-token read and real turns. Keep them out of each other's history."""

    def __init__(self, cfg, body, *, grace=0.15):
        self.started = time.perf_counter()
        self.stop = threading.Event()
        self.connection = http.client.HTTPConnection(
            "127.0.0.1", cfg["port"], timeout=180
        )
        self.info = None
        self.thread = threading.Thread(
            target=self._run, args=(cfg["key"], body, grace), daemon=True
        )
        self.thread.start()

    def _run(self, key, body, grace):
        if self.stop.wait(grace):
            self.info = "Skipped file preload because input was ready."
            return
        conn = self.connection
        try:
            headers = {
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
            }
            request = dict(body, temperature=0, stream=False, max_tokens=1)
            request.pop("stream_options", None)
            conn.connect()
            if self.stop.is_set():
                self.info = "Skipped file preload because input was ready."
                return
            conn.request(
                "POST", "/v1/chat/completions", json.dumps(request).encode(), headers
            )
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError("Non-success status")
            usage = json.loads(response.read())["usage"]
            n = int(usage["prompt_tokens"])
            generated = int(usage["completion_tokens"])
            detail = usage.get("prompt_tokens_details") or {}
            cached = int(detail.get("cached_tokens") or 0)
            if generated != 1 or not 0 <= cached <= n or n < 1:
                raise ValueError("Unexpected read size")
            elapsed = time.perf_counter() - self.started
            self.info = (
                f"File preload took {elapsed:.3f} s, {n} input tokens, "
                f"{cached} reused, 1 token discarded."
            )
        except (OSError, http.client.HTTPException, KeyError, TypeError, ValueError):
            self.info = "File preload failed. Sending the full prompt normally."
        finally:
            conn.close()

    def finish(self):
        # If the question is already available, skip the optional first call.
        self.stop.set()
        self.thread.join()
        if self.info is None:
            raise RuntimeError("Missing preload result")
        return self.info

    def close(self):
        self.stop.set()
        sock = self.connection.sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.thread.join(timeout=0.5)
