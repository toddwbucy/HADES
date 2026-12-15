#!/usr/bin/env bash
# Fetch the pinned docling.rs ONNX models into <target-dir>.
#
# Usage: fetch_docling_models.sh <target-dir>
#
# Fetches every file listed in docling-models.sha256, not only the ones
# hades-extractor's REQUIRED_MODELS names: that list is the one place the exact
# set the pipeline may load (fp32 siblings, .data sidecars, manifests) is
# pinned, and a partial copy would fail late and confusingly. About 2.1 GB.
#
# Every file is verified against its pinned sha256. A download lands under a
# temporary name in the target directory and is moved into place only once it
# verifies, so an interrupted run never leaves a file that looks valid but is
# not. A file already present with the right hash is skipped, so a second run
# makes no network calls.
#
# Environment overrides (used by the tests):
#   DOCLING_RS_MODELS_URL     release base URL
#   DOCLING_RS_MODELS_SHA256  pinned list, default docling-models.sha256 here
#
# This script is never run as part of an install; run it when asked to.
set -euo pipefail

BASE_URL="${DOCLING_RS_MODELS_URL:-https://github.com/docling-project/docling.rs/releases/download/models-v1}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PINNED="${DOCLING_RS_MODELS_SHA256:-$HERE/docling-models.sha256}"

if [ "$#" -ne 1 ]; then
  echo "usage: $0 <target-dir>" >&2
  exit 2
fi
TARGET="$1"
[ -f "$PINNED" ] || { echo "error: pinned list $PINNED not found" >&2; exit 1; }

# Local path -> release asset name, as upstream's download_dependencies.sh does
# at v2.100.1: code_formula/* carry a cf_ prefix on the release, tableformer/*
# are flattened, everything else keeps its name.
asset_for() {
  case "$1" in
    code_formula/*) echo "cf_${1#code_formula/}" ;;
    tableformer/*) echo "${1#tableformer/}" ;;
    *) echo "$1" ;;
  esac
}

sha_of() { sha256sum "$1" | cut -d' ' -f1; }

# Directories this script creates are 0755 and files 0644 whatever the umask or
# the user running it: the service runs as User=hades under ReadOnlyPaths and
# must be able to traverse and read what an operator or root fetched.
mkdir_open() { # <dir>
  [ -d "$1" ] && return 0
  mkdir_open "$(dirname "$1")"
  mkdir "$1"
  chmod 0755 "$1"
}
mkdir_open "$TARGET"
tmp=""
trap '[ -z "$tmp" ] || rm -f "$tmp"' EXIT

while read -r want rel; do
  [ -n "$want" ] || continue
  dest="$TARGET/$rel"
  if [ -f "$dest" ] && [ "$(sha_of "$dest")" = "$want" ]; then
    # Only the owner (or root) can chmod, so a file another user fetched must
    # not abort the re-check: warn and carry on.
    if [ "$(stat -c %a "$dest")" != 644 ] && ! chmod 0644 "$dest" 2>/dev/null; then
      echo "warning: $rel is not mode 0644 and cannot be changed by this user; the service user may not be able to read it" >&2
    fi
    echo "  = $rel (verified)" >&2
    continue
  fi
  mkdir_open "$(dirname "$dest")"
  tmp="$(mktemp "$(dirname "$dest")/.$(basename "$rel").XXXXXX")"
  echo "  > $rel" >&2
  curl -fsSL --proto '=https' --retry 8 --connect-timeout 30 \
    -o "$tmp" "$BASE_URL/$(asset_for "$rel")"
  got="$(sha_of "$tmp")"
  if [ "$got" != "$want" ]; then
    echo "error: $rel: sha256 mismatch (expected $want, got $got); removed" >&2
    rm -f "$tmp"
    tmp=""
    exit 1
  fi
  # mktemp makes the file 0600; the service user could not read it.
  chmod 0644 "$tmp"
  mv "$tmp" "$dest"
  tmp=""
done < "$PINNED"
echo "docling.rs models verified in $TARGET" >&2
