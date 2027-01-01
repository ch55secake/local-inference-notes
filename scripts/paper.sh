#!/bin/bash
# Rebuild the notes in a private directory with a pinned source date.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export SOURCE_DATE_EPOCH=1798588800 FORCE_SOURCE_DATE=1 TZ=UTC
mkdir -p pdf

typeset_note() {
    local paper=$1 tables=$2
    python3 -SB "paper/$tables.py" --out "$work/$tables.tex"
    cmp "$work/$tables.tex" "paper/$tables.tex"
    cp "paper/$paper.tex" "$work/"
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
    cp "$work/$paper.pdf" "pdf/$paper.pdf"
}

typeset_note 01-prompt-vocabulary tables
typeset_note 02-command-latency clients
typeset_note 03-source-proposals copying
typeset_note 04-scoring-costs projections
typeset_note 05-long-context windows
typeset_note 06-changing-files revisions
typeset_note 07-python-completions starts
typeset_note 08-project-layout layout
typeset_note 09-chat-checkpoints turns
