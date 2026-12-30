#!/bin/bash
# Rebuild the first paper in a private directory with a pinned source date.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export SOURCE_DATE_EPOCH=1798588800 FORCE_SOURCE_DATE=1 TZ=UTC
python3 -SB paper/tables.py --out "$work/tables.tex"
cmp "$work/tables.tex" paper/tables.tex
cp paper/01-prompt-vocabulary.tex "$work/"
paper=01-prompt-vocabulary
(
    cd "$work"
    for pass in 1 2 3; do
        if ! pdflatex -interaction=nonstopmode -no-shell-escape -halt-on-error \
                -file-line-error "$paper.tex" >"$paper.$pass.out"; then
            tail -50 "$paper.$pass.out"
            exit 1
        fi
    done
    if grep -E 'Overfull|undefined references|undefined citations|Warning: Citation|Warning: Reference|Rerun to get' "$paper.log"; then
        echo "Inspect the reported typesetting problems." >&2
        exit 1
    fi
    grep 'Output written on' "$paper.log"
)
mkdir -p pdf
cp "$work/$paper.pdf" "pdf/$paper.pdf"
