# Focus Pair

Use this experimental build on a private, single-user RTX 3060 host when switching between two long attached files. It uses Qwen3.5-4B AWQ and the pinned vLLM 0.36.0 installation. The file option gives existing checkpoints eviction priority. It preserves the ordinary chat template and uses the standard Sprint4 verifier. The cache can still evict any entry. A first read or full reload still costs tens of seconds. Cache hits can change rounding and later answers.

## Try two files

Extract `focus-pair.zip` into a new directory under `~/qwen35` on the prepared host. Stop the previous server first. The model, compiler cache, headers and Python environment stay in the parent directory. Leave this terminal open while testing.

```sh
cd ~/qwen35/focus-pair
python3 -SB temperatures.py --serve demo
```

In a second terminal, run the following command with the path to a large text file. Use another terminal with a different file for the second chat.

```sh
cd ~/qwen35/focus-pair
python3 -SB ask9.py demo --context first.txt --chat --keep-file --gaps --temperature 0 --seed 731 --drafts 4
```

Use one request at a time. Ask a short question in each chat to open the two files. Then alternate between them. `:reset` drops previous messages while keeping the attachment. `:reload` rereads the attachment and clears the history if its contents changed. Check the reused input count and time to first text after each switch. Finish each chat with Ctrl-D and run `bash stop.sh demo` to release the GPU.

* Omit `--keep-file` in both terminals for the original priorities. Restart before a comparison so that neither method inherits the other’s cache.
* This version is for text attachments in the 32K to 65K range. Input, history and response share the 131,072-token window. The option has no effect outside the tested worker's eligibility range.
* The worker remembers up to two paths made of existing cache keys. When a complete path exists it moves the unused pages towards the end of the eviction queue. It cannot rebuild lost entries. Other documents can fall out of cache sooner.
* Use this on one person's local server. The priority list spans chat sessions and cache groups. The test switches between two clients sequentially. It does not cover simultaneous requests, multiple users, arbitrary model versions or remote access.

For details on the underlying file client and optional edit mode see [the bundled guide](SOURCE-EDITS.md).
