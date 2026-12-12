#!/usr/bin/env bash
# Compile in a fresh directory so old auxiliary files cannot affect references.
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 scripts/analysis/paper_data.py
root="$(pwd -P)"
# Also support an optional TeX Live user tree inside the working copy.
if [[ -f "$root/.cache/texmf/tex/latex/acmart/acmart.cls" ]]; then
    export TEXMFHOME="${TEXMFHOME:-$root/.cache/texmf}"
    export TEXMFVAR="${TEXMFVAR:-$root/.cache/texlive}"
    export TEXMFCONFIG="${TEXMFCONFIG:-$root/.cache/texconfig}"
fi
name=CSCI5540_Group7_Final_Report
build="$(mktemp -d)"
trap 'rm -rf -- "$build"' EXIT
cp "report/$name.tex" "$build/"
cp -R report/paper "$build/"
cd "$build"
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1797080400}" FORCE_SOURCE_DATE=1
for pass in 1 2 3; do
    pdflatex -file-line-error -interaction=nonstopmode -halt-on-error "$name.tex" >latex.log || {
        tail -40 latex.log
        exit 1
    }
    if [[ "$pass" == 1 ]]; then
        bibtex "$name"
    fi
done
grep -E 'Warning|Overfull|Output written' latex.log || true
if grep -Eq 'undefined (references|citations)|multiply defined' latex.log; then
    exit 1
fi
cp "$name.pdf" "$root/report/"
