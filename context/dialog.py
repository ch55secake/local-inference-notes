"""In-memory document and turn history for the local Qwen client."""

from pathlib import Path


class Conversation:
    def __init__(self, document=None, *, chat=False):
        self.chat = chat
        self.history = []
        self.prefix = ""
        if document is not None:
            path = Path(document)
            if not path.is_file():
                raise ValueError("Specify a regular UTF-8 text file for --context.")
            text = path.read_text(encoding="utf-8")
            if not text.strip():
                raise ValueError("The context file is empty.")
            self.prefix = text + "\n\n"

    def messages(self, prompt):
        user = {"role": "user", "content": prompt}
        if not self.history:
            user["content"] = self.prefix + prompt
        return [*self.history, user]

    def commit(self, turns, reply):
        if self.chat:
            self.history = [*turns, {"role": "assistant", "content": reply}]

    def reset(self):
        self.history = []

    def introduction(self):
        if self.chat:
            return "Chat remembers this session. Type :reset to clear turns and keep the document. Ctrl-D to exit."
        return "Each line starts a separate request with the same optional document. Ctrl-D to exit."


def report(usage, maximum):
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    used = usage.get("prompt_tokens")
    if used is None:
        return "The server did not report input size."
    generated = usage["completion_tokens"]
    reuse = "" if cached is None else f", {cached:,} reused"
    return f"{used:,} input tokens{reuse}. Context used {used + generated:,} of {maximum:,} tokens."


def suffix_length(cfg, prompt):
    """Count the changing question, including its template. No model generation."""
    import http.client
    import json

    body = {
        "model": "bench",
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {
        "Authorization": "Bearer " + cfg["key"],
        "Content-Type": "application/json",
    }
    conn = http.client.HTTPConnection("127.0.0.1", cfg["port"], timeout=15)
    try:
        conn.request("POST", "/tokenize", json.dumps(body).encode(), headers)
        response = conn.getresponse()
        if response.status != 200:
            return None
        # Leave a small margin for tokens that span the join.
        return int(json.loads(response.read())["count"]) + 2
    except (http.client.HTTPException, OSError, ValueError, KeyError, TypeError):
        # A missing checkpoint only affects latency.
        return None
    finally:
        conn.close()
