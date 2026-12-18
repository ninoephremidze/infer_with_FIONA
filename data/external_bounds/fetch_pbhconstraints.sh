#!/bin/bash
# Fetch the digitized PBH constraints of Carr et al. 2026 (arXiv:2601.06024) from github.com/vianvask/PBHconstraints
# (MIT license, Ville Vaskonen), pinned to the commit used for Paper II (ef2fb03, 2026-12-08), into
# data/external_bounds/PBHconstraints/ (not committed: add data/external_bounds/PBHconstraints/ to .gitignore).
# Only the .dat tables, LICENSE and README.md are kept (the 11 MB Mathematica notebook is dropped).
#
#   bash data/external_bounds/fetch_pbhconstraints.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="$HERE/PBHconstraints"
COMMIT=ef2fb03aa0f6c3fab58e9b23ee64331e88c75a86
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
git clone -q https://github.com/vianvask/PBHconstraints.git "$TMP/repo"
git -C "$TMP/repo" checkout -q "$COMMIT"
mkdir -p "$DEST"
cp "$TMP"/repo/*.dat "$TMP/repo/LICENSE" "$TMP/repo/README.md" "$DEST/"
echo "$COMMIT" > "$DEST/SOURCE_COMMIT"
# md5 of the sorted 'md5sum *.dat' listing of the paper's copy
SUM=$(cd "$DEST" && md5sum *.dat | md5sum | cut -d' ' -f1)
if [ "$SUM" = df066f887691a877937674ec063a0005 ]; then echo "PBHconstraints: $(ls "$DEST"/*.dat | wc -l) tables, identical to the paper's copy"
else echo "PBHconstraints: tables differ from the paper's copy (md5 of listing $SUM)"; fi
