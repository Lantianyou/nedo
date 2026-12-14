#!/usr/bin/env bash
# sync_sha.sh [--resolve-only] [jj-revset-or-git-ref]
# Resolves a jj revision (or git ref) to an immutable 40-char commit SHA,
# pushes it to the NFS bare mirror (/data/shared/nedo-mirror.git),
# and materializes an immutable checkout at /data/shared/checkouts/<short_sha>.
# Prints the remote checkout path (or resolved FULL_SHA with --resolve-only) on stdout.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RESOLVE_ONLY=0
if [ "${1:-}" = "--resolve-only" ]; then
  RESOLVE_ONLY=1
  shift
fi
REF="${1:-HEAD}"
HOST="${NEDO_SYNC_HOST:-gpu-130}"
CLUSTER_HOSTS="${NEDO_CLUSTER_HOSTS:-gpu-130 gpu-131 gpu-133}"
MIRROR="/data/shared/nedo-mirror.git"
CHECKOUT_BASE="/data/shared/checkouts"

cd "$REPO_ROOT"

GIT_DIR_ARG=()
if command -v jj >/dev/null 2>&1 && jj --no-pager root >/dev/null 2>&1; then
  JJ_GIT_ROOT="$(jj --no-pager git root)"
  GIT_DIR_ARG=(--git-dir="$JJ_GIT_ROOT")
  TARGET_REV="$REF"
  if [ "$REF" = "HEAD" ]; then
    AT_EMPTY="$(jj --no-pager log --no-graph -r '@' -T 'empty')"
    AT_DESC="$(jj --no-pager log --no-graph -r '@' -T 'description.first_line()')"
    if [ "$AT_EMPTY" = "true" ] && [ -z "$AT_DESC" ]; then
      TARGET_REV="@-"
    else
      TARGET_REV="@"
      if [ -z "$AT_DESC" ]; then
        AT_CHG="$(jj --no-pager log --no-graph -r '@' -T 'change_id.short(8)')"
        echo "NOTE: jj working copy @ ($AT_CHG) has no description; syncing snapshot" >&2
      fi
    fi
  fi
  FULL_SHA="$(jj --no-pager log --no-graph -r "$TARGET_REV" -T 'commit_id' 2>/dev/null || git "${GIT_DIR_ARG[@]}" rev-parse "$REF")"
  if ! [[ "$FULL_SHA" =~ ^[0-9a-f]{40}$ ]]; then
    echo "ERROR: revision '$REF' (target '$TARGET_REV') did not resolve to a single 40-char commit SHA: $FULL_SHA" >&2
    exit 1
  fi
  SHORT_SHA="${FULL_SHA:0:10}"
else
  FULL_SHA="$(git rev-parse "$REF")"
  SHORT_SHA="$(git rev-parse --short=10 "$FULL_SHA")"
  if ! git diff-index --quiet HEAD --; then
    echo "WARNING: working tree has uncommitted changes; syncing committed SHA $SHORT_SHA" >&2
  fi
fi

if [ "$RESOLVE_ONLY" -eq 1 ]; then
  echo "$FULL_SHA"
  exit 0
fi

if [ "$REF" = "HEAD" ] && [ "${NEDO_ALLOW_STALE_MAIN:-0}" != "1" ]; then
  for BASE_REF in main refs/remotes/origin/main; do
    if BASE_SHA="$(git ${GIT_DIR_ARG[@]+"${GIT_DIR_ARG[@]}"} rev-parse --verify --quiet "${BASE_REF}^{commit}" 2>/dev/null)"; then
      if ! git ${GIT_DIR_ARG[@]+"${GIT_DIR_ARG[@]}"} merge-base --is-ancestor "$BASE_SHA" "$FULL_SHA" 2>/dev/null; then
        BEHIND="$(git ${GIT_DIR_ARG[@]+"${GIT_DIR_ARG[@]}"} rev-list --count "${FULL_SHA}..${BASE_SHA}" 2>/dev/null || echo "?")"
        echo "ERROR: HEAD (${SHORT_SHA}) is behind ${BASE_REF} (${BASE_SHA:0:7}) by ${BEHIND} commit(s)." >&2
        echo "       Rebase onto or merge ${BASE_REF} first (e.g. 'git fetch origin main && git rebase main'), or set NEDO_ALLOW_STALE_MAIN=1 for intentional historical runs." >&2
        exit 1
      fi
    fi
  done
fi

ssh -o ConnectTimeout=10 "$HOST" "mkdir -p '$CHECKOUT_BASE' && if [ ! -d '$MIRROR' ]; then git init --bare '$MIRROR' >/dev/null; fi"

# Push exact commit object to NFS bare mirror over SSH
git ${GIT_DIR_ARG[@]+"${GIT_DIR_ARG[@]}"} push --force "ssh://${HOST}${MIRROR}" "${FULL_SHA}:refs/heads/sha-${SHORT_SHA}" >/dev/null 2>&1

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

# Revalidate NFS directory caches on peer worker nodes so immediate launches
# on gpu-131/gpu-133 never hit negative dentry cache ENOENT for a brand-new checkout.
if [ "${NEDO_SKIP_NFS_WARM:-0}" != "1" ]; then
  WARM_PIDS=()
  WARM_HOSTS=()
  for PEER in $CLUSTER_HOSTS; do
    if [ "$PEER" = "$HOST" ]; then
      continue
    fi
    ssh -o BatchMode=yes -o ConnectTimeout=8 "$PEER" bash -s -- "$CHECKOUT_BASE" "$DEST" "$FULL_SHA" <<'WARM' >&2 &
set -euo pipefail
BASE="$1"
DEST="$2"
FULL_SHA="$3"
for _attempt in 1 2 3 4 5; do
  ls -A "$BASE" >/dev/null 2>&1 || true
  if [ "$(cat "$DEST/.nedo_sha" 2>/dev/null || true)" = "$FULL_SHA" ]; then
    exit 0
  fi
  sleep 0.5
done
echo "ERROR: checkout $DEST not visible on $(hostname) after NFS refresh" >&2
exit 1
WARM
    WARM_PIDS+=("$!")
    WARM_HOSTS+=("$PEER")
  done
  WARM_FAIL=0
  for idx in "${!WARM_PIDS[@]}"; do
    if ! wait "${WARM_PIDS[$idx]}"; then
      echo "ERROR: NFS checkout visibility check failed on ${WARM_HOSTS[$idx]} for $DEST" >&2
      WARM_FAIL=1
    fi
  done
  if [ "$WARM_FAIL" -ne 0 ]; then
    exit 1
  fi
fi

echo "$DEST"
