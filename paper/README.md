# Research papers

[Local Inference Notes](../README.md) · [Interactive results](../index.html) · [Build the papers](#build)

For long coding sessions, start with **09** on switching chats, **06** on changing files and **08** on file order. Each note includes the measurements, the limits of the comparison and the sources used.

## Drafts and response time

### 01 · The cost of a missing draft token in single-stream code editing

[Read the PDF](../pdf/01-prompt-vocabulary.pdf) · [LaTeX](01-prompt-vocabulary.tex) · [Tables](tables.tex)

One missing token can end a draft early. We tested four lists of tokens on one GPU with an approximate verifier. The [protocol](../vocabulary/PROTOCOL.md), [all four lists](../vocabulary/data/lists/) and [replay guide](../vocabulary/REPLAY.md) are part of the study.

### 02 · How long until the first word? Timing a local language model from the shell

[Read the PDF](../pdf/02-command-latency.pdf) · [LaTeX](02-command-latency.tex) · [Tables](clients.tex)

The second paper measures a caller's wait across [fresh commands and open clients](../client/README.md), then contrasts ordinary launch times with [seconds-long stalls](../residency/README.md) on a busy host.

### 03 · Copying or predicting the next block in a code edit

[Read the PDF](../pdf/03-source-proposals.pdf) · [LaTeX](03-source-proposals.tex) · [Tables](copying.tex)

The third paper compares [neural proposals and source lookup](../lookup/README.md). It separates the number of rounds from their duration. The follow-ups retain the checkpoint's original output projection and extend the test to [Go and JavaScript](../lookup/WIDE.md).

### 04 · Two costs of vocabulary scoring in speculative decoding

[Read the PDF](../pdf/04-scoring-costs.pdf) · [LaTeX](04-scoring-costs.tex) · [Tables](projections.tex)

The fourth paper compares two changes. The [DFlash experiment](../dflash/README.md) makes the proposal model score fewer tokens. The [output layer experiment](../projection/README.md) changes the scores used for verification and measures the difference on identical hidden states.

## Long inputs and editing

### 05 · When can the second question skip the file?

[Read the PDF](../pdf/05-long-context.pdf) · [LaTeX](05-long-context.tex) · [Tables](windows.tex)

The fifth paper separates prefill from streaming and compares two ways of preserving a common input. [Inspect the twelve paired files](../context/explorer.html) or [replay the study](../context/README.md) on an already prepared host.

### 06 · How much of a changed file must a model read again?

[Read the PDF](../pdf/06-changing-files.pdf) · [LaTeX](06-changing-files.tex) · [Tables](revisions.tex)

The sixth paper measures single requests at 32K to 65K tokens. It separates the cost of reading a new file from the cost of editing it and returning to it.

It also tests prompt lookup with a fallback to neural drafting on [36 new Python commands](../midrange/tables/source-drafts/terminal_edit_summary.csv). A [repeat with wider drafts](../midrange/tables/source-drafts/fast_terminal_summary.csv) timed the edit, the first read and the pauses separately. The [interactive comparison](../midrange/explorer.html?run=terminal13&band=49152#drafts) shows the requested change and the differences in the returned code. The [two-terminal comparison](../midrange/explorer.html#two-files) shows when file priority prevented complete reloads and when it made little difference. [Inspect the edits](../midrange/explorer.html#drafts) or [replay the experiments](../midrange/README.md).

### 07 · Where should a Python completion start?

[Read the PDF](../pdf/07-python-completions.pdf) · [LaTeX](07-python-completions.tex) · [Tables](starts.tex)

The seventh paper tests [supplying the start of a function](../midrange/explorer.html#function-start) before requesting an edit. It compares exact text, parsed structure and the wrong answers admitted by a syntax check. Inspect [one token at a time](../midrange/explorer.html#one-token) or [try the optional client](../midrange/START-NAME.md).

### 08 · Where should the files go in a long Python prompt?

[Read the PDF](../pdf/08-project-layout.pdf) · [LaTeX](08-project-layout.tex) · [Tables](layout.tex)

The eighth paper measures what happens when we [change the order of files](../midrange/ORDER.md), repeat Python declarations or reuse a shorter prefix. It counts agreement with a fresh read separately from correctness against the source.

## Chat history

### 09 · Which checkpoint can the next chat turn reuse?

[Read the PDF](../pdf/09-chat-checkpoints.pdf) · [LaTeX](09-chat-checkpoints.tex) · [Tables](turns.tex)

The ninth paper follows [two conversations](../midrange/README.md#two-chats-without-a-reset) from 65K to 71K input tokens. It traces one 36-second reload to a checkpoint two tokens past the shared prefix. Replaying identical inputs isolates time spent waiting for text. [Six more switches](../index.html#later-turns) show what happens after a second chat reaches 70K tokens.

## Build

Run the following commands at the repository root. The data replay needs Python 3.11 or newer and Bash. The last command also needs pdfLaTeX. The reference build used TeX Live 2025. The script disables shell escape and puts intermediate TeX files in a temporary directory.

```sh
python3 -SB scripts/verify.py
python3 -SB paper/tables.py
python3 -SB paper/clients.py
python3 -SB paper/copying.py
python3 -SB paper/projections.py
python3 -SB paper/windows.py
python3 -SB paper/revisions.py
python3 -SB paper/starts.py
python3 -SB paper/layout.py
python3 -SB paper/turns.py
bash scripts/paper.sh
```

Each paper can also be built from just its two TeX files in one directory. Run pdfLaTeX three times on the main file for citations and cross-references. The generated tables are checked against the CSVs and recorded tokens by the repository verifier. Timing ratios use unrounded quantities.

Author credit goes to ch55secake. Codex assisted with implementation, experiments, analysis and writing.
