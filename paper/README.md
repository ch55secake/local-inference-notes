# Papers

[The cost of a missing draft token in single-stream code editing](../pdf/01-prompt-vocabulary.pdf) · [LaTeX source](01-prompt-vocabulary.tex) · [Generated tables](tables.tex)

The first study uses an unmodified LaTeX article class and monochrome figures. It reports a single GPU and an approximate verifier. The [protocol](../vocabulary/PROTOCOL.md), [all four lists](../vocabulary/data/lists/) and [replay guide](../vocabulary/REPLAY.md) are part of the study.

[How long until the first word? Timing a local language model from the shell](../pdf/02-command-latency.pdf) · [LaTeX source](02-command-latency.tex) · [Generated tables](clients.tex)

The second paper measures a caller's wait across [fresh commands and open clients](../client/README.md), then contrasts ordinary launch times with [seconds-long stalls](../residency/README.md) on a busy host.

[Copying or predicting the next block in a code edit](../pdf/03-source-proposals.pdf) · [LaTeX source](03-source-proposals.tex) · [Generated tables](copying.tex)

The third paper compares [neural proposals and source lookup](../lookup/README.md). It separates the number of rounds from their duration. The follow-ups retain the checkpoint's original output projection and extend the test to [Go and JavaScript](../lookup/WIDE.md).

[Two costs of vocabulary scoring in speculative decoding](../pdf/04-scoring-costs.pdf) · [LaTeX source](04-scoring-costs.tex) · [Generated tables](projections.tex)

The fourth paper compares two changes. The [DFlash experiment](../dflash/README.md) makes the proposal model score fewer tokens. The [output layer experiment](../projection/README.md) changes the scores used for verification and measures the difference on identical hidden states.

[When can the second question skip the file?](../pdf/05-long-context.pdf) · [LaTeX source](05-long-context.tex) · [Generated tables](windows.tex)

The fifth paper separates prefill from streaming and compares two ways of preserving a common input. [Inspect the twelve paired files](../context/explorer.html) or [replay the study](../context/README.md) on an already prepared host.

## Build

Run the following commands at the repository root. The data replay needs Python 3.11 or newer and Bash. The last command also needs pdfLaTeX. The reference build used TeX Live 2025. The script disables shell escape and puts intermediate TeX files in a temporary directory.

```sh
python3 -SB scripts/verify.py
python3 -SB paper/tables.py
python3 -SB paper/clients.py
python3 -SB paper/copying.py
python3 -SB paper/projections.py
python3 -SB paper/windows.py
bash scripts/paper.sh
```

Each paper can also be built from just its two TeX files in one directory. Run pdfLaTeX three times on the main file for citations and cross-references. The generated tables are checked against the CSVs and recorded tokens by the repository verifier. Timing ratios use unrounded quantities.

Author credit goes to ch55secake. Codex assisted with implementation, experiments, analysis and writing.
