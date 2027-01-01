# Try the previous answer in chat

[Experiment](explorer.html#chat) · [Three turns with code](explorer.html#dialogue) · [Ordinary Focus setup](CHAT.md) · [Generator](turn_client.py)

When Qwen3.5 starts an answer with thinking disabled, its template supplies an empty block before the visible text. The usual history format omits that block. Keeping it can let vLLM reuse some of the answer on the next request.

**This changes the prompt.** It can change later replies. The test uses Qwen3.5-4B AWQ with the prepared Focus BF16 installation. It does not request hidden reasoning. The script adds only the fixed empty header, never prints it, and leaves the conversation in memory in its usual form.

In [two eight-turn terminal chats](tables/file-chats/terminal_history_summary.csv) with 49K logs the median wait for a ticket fell from 490 to 222.5 ms and both settings returned eight correct tickets. Seven of eight writing replies changed. With [alternating long chats](tables/file-chats/chat_summary.csv), extra file reloads outweighed the follow-up savings. Leave this option off when the original prompt or exact reply matters.

## Installation

Extract `focus.zip` under `~/qwen35` on a prepared GPU host. Put the separate `ask_history.py` from the offline kit beside `focus/ask9.py`. Keep the original client in place. If working from the source repository instead, the following command creates that extra script in a matching Focus directory.

```sh
python3 -SB midrange/turn_client.py "$HOME/qwen35/focus"
```

Start the usual server in one terminal. Leave it open.

```sh
cd ~/qwen35/focus
python3 -SB temperatures.py --serve demo
```

In another terminal, attach a text file and ask for something substantial. Then ask a question about the previous reply. For example, ask for a Python parser for a log, then ask what the first parameter is called.

```sh
cd ~/qwen35/focus
python3 -SB ask_history.py demo --chat --retain-header --gaps \
  --temperature 0 --seed 731 --drafts 4 --context project.txt
```

The timing report gives the input length, reused tokens and time to first visible text. Short answers may end before another usable checkpoint. If you want to compare the two settings, omit `--retain-header` for ordinary history and warm the file independently before each comparison. A cache miss can outweigh many faster follow-ups.

* `:reset` clears the turns and keeps the attached file.
* `:reload` rereads the file. A change clears the earlier turns.
* Ctrl-D exits the client. Run `bash stop.sh demo` to release the GPU.

The option works in text chat with normal verification. An empty answer or earlier answer containing reasoning, role or tool markers makes the client fall back to ordinary history. Use it on a private single-user endpoint. The checks in the paper cover ticket retrieval and two identifiers from newly generated code. They do not measure the quality of the long answers.
