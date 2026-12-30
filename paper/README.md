# Papers

[The cost of a missing draft token in single-stream code editing](../pdf/01-prompt-vocabulary.pdf) · [LaTeX source](01-prompt-vocabulary.tex) · [Generated tables](tables.tex)

The first study uses an unmodified LaTeX article class and monochrome figures. It reports a single GPU and an approximate verifier. The [protocol](../vocabulary/PROTOCOL.md), [all four lists](../vocabulary/data/lists/) and [replay guide](../vocabulary/REPLAY.md) are part of the study.

## Build

Run the following commands at the repository root. The data replay needs Python 3.11 or newer and Bash. The last command also needs pdfLaTeX. The reference build used TeX Live 2025. The script disables shell escape and puts intermediate TeX files in a temporary directory.

```sh
python3 -SB scripts/verify.py
python3 -SB paper/tables.py
bash scripts/paper.sh
```

The paper can also be built from just the two TeX files in one directory. Run pdfLaTeX three times on the main file for citations and cross-references. The generated tables are checked against the CSVs and recorded tokens by the repository verifier. Timing ratios use unrounded quantities.

Author credit goes to ch55secake. Codex assisted with implementation, experiments, analysis and writing.
