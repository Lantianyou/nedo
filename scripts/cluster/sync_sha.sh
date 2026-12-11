#!/usr/bin/env bash
# sync_sha.sh [commit-ish]
# Pushes current commit to the NFS bare mirror (/data/shared/nedo-mirror.git)
# and materializes an immutable checkout at /data/shared/checkouts/<short_sha>.
# Prints the remote checkout path on stdout.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REF="${1:-HEAD}"
HOST="${NEDO_SYNC_HOST:-gpu-130}"
MIRROR="/data/shared/nedo-mirror.git"
CHECKOUT_BASE="/data/shared/checkouts"

cd "$REPO_ROOT"
FULL_SHA="$(git rev-parse "$REF")"
SHORT_SHA="$(git rev-parse --short=10 "$FULL_SHA")"

if ! git diff-index --quiet HEAD --; then
  echo "WARNING: working tree has uncommitted changes; syncing committed SHA $SHORT_SHA" >&2
fi

ssh -o ConnectTimeout=10 "$HOST" "mkdir -p '$CHECKOUT_BASE' && if [ ! -d '$MIRROR' ]; then git init --bare '$MIRROR' >/dev/null; fi"

# Push exact commit object to NFS bare mirror over SSH
git push --force "ssh://${HOST}${MIRROR}" "${FULL_SHA}:refs/heads/sha-${SHORT_SHA}" >/dev/null 2>&1

DEST="${CHECKOUT_BASE}/${SHORT_SHA}"
ssh -o ConnectTimeout=10 "$HOST" bash -s -- "$MIRROR" "$DEST" "$FULL_SHA" <<'REMOTE'
set -euo pipefail
MIRROR="$1"
DEST="$2"
FULL_SHA="$3"
if [ -d "$DEST/.git" ] || [ -f "$DEST/.nedo_sha" ]; then
  if [ "$(cat "$DEST/.nedo_sha" 2>/dev/null || true)" = "$FULL_SHA" ]; then
    exit 0
  fi
  rm -rf "$DEST"
fi
TMP="${DEST}.tmp.$$"
rm -rf "$TMP"
mkdir -p "$TMP"
git --git-dir="$MIRROR" archive "$FULL_SHA" | tar -x -C "$TMP"
printf '%s\n' "$FULL_SHA" > "$TMP/.nedo_sha"
mv "$TMP" "$DEST"
REMOTE

echo "$DEST"
