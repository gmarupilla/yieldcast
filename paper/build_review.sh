#!/usr/bin/env bash
# Build the single-column double-space review version per IEEE GRSL submission rules.
# Source of truth is main.tex; this script only switches the document-class options.
set -e
cd "$(dirname "$0")"

sed -E 's|\\documentclass\[journal\]\{IEEEtran\}|\\documentclass[journal,draftcls,onecolumn,12pt]{IEEEtran}|' \
    main.tex > main_review.tex

pdflatex -interaction=nonstopmode main_review.tex >/dev/null 2>&1 || true
bibtex main_review >/dev/null 2>&1 || true
pdflatex -interaction=nonstopmode main_review.tex >/dev/null 2>&1 || true
pdflatex -interaction=nonstopmode main_review.tex 2>&1 | grep -E '(Output|Error)' | tail -3

# Rename outputs to the names IEEE asks for
[ -f main.pdf ]        && cp main.pdf        SubmittedTwoColumn.pdf
[ -f main_review.pdf ] && mv main_review.pdf SubmittedSingleColumn.pdf

echo "---"
ls -la SubmittedTwoColumn.pdf SubmittedSingleColumn.pdf 2>/dev/null

# Cleanup intermediate review files
rm -f main_review.{tex,aux,log,bbl,blg,out}
