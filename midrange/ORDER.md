# Keep a stable file order

Use [pack_context.py](pack_context.py) to put a few frequently edited files at the end of one attachment. Every listed file goes into the prompt in full. A later change can then leave a longer prefix available for reuse. Pick the order once for the session.

## Try it with a local project

Run the following from the project root on the machine that runs the client. Change the three example paths. The script path assumes you installed it in `~/qwen35/project-files`. If you use the offline kit directly, point `packer` to the script beside `index.html`. List only files you intend the local model to read. Check the attachment before sending it, especially if your tree contains configuration or credentials.

```bash
packer="$HOME/qwen35/project-files/pack_context.py"
directory=$(mktemp -d) && attachment="$directory/source.txt"
write_attachment() {
  test -n "$attachment" || return 1
  python3 -SB "$packer" --active src/parse.py --active tests/test_parse.py \
    src/parse.py src/types.py tests/test_parse.py >"$attachment.new" &&
    mv "$attachment.new" "$attachment"
}
write_attachment && printf '%s\n' "$attachment"
```

The script reads the named UTF-8 files from the current directory. It preserves the relative order of all unmarked paths and appends marked paths in the order of the `--active` arguments. Each marked file also needs to appear in the input list. The example writes a replacement beside the attachment and moves it into place only if the command succeeds.

With the 90% client (see the README in `pool90.zip`) already running as `demo`, start a chat in that shell.

```bash
(
  cd ~/qwen35/pool90 &&
  python3 -SB ask9.py demo --chat --context "$attachment" --keep-file --gaps
)
```

To update the attachment from another shell, use the same project directory, function, script and **same printed attachment path**. Save the source changes, run `write_attachment` again and type `:reload` in the chat. A changed file starts a fresh conversation. An alternative is to leave the chat with Ctrl-D, rebuild the attachment in the first shell and run the client again against the same server.

## Picking files

Put the file most likely to change near the end. If several files change about equally often, try the largest of that group first. In a simple count of the text that follows an edit, this leaves less unchanged material after the other files. Reordering after every edit can invalidate the shared prefix. Edits outside the selected group can become more expensive.

Changing order can also change what the model answers. Always check the result against the actual source. The script never imports or runs the files in the attachment.

## Include a Python function index

To add a fixed list of declarations at the end, use the same script with `--python-index end`.

```bash
python3 -SB "$packer" --python-index end -- src/parse.py src/types.py tests/test_parse.py
```

The list repeats module-level function signatures grouped by path, including async functions, defaults and annotations. The original files stay in full. It skips nested functions and methods. Each Python file has to parse with the interpreter you use. The example prints the attachment. Use the same temporary-file pattern above to send it to chat.

In the measured 53-file project, the end index added 1,913 tokens. It improved parameter questions from 16 of 24 to 19 of 24 and left the first-call question at 1 of 24. Check actual code before relying on an answer.

The index takes extra prompt space. With `--python-index front`, any change to an early signature can also invalidate reuse of the following files. Rebuild the attachment after editing. The study measured this option separately from moving active files.
