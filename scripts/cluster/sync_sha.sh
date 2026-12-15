#!/usr/bin/env bash
# sync_sha.sh [--resolve-only] [--snapshot] [jj-revset-or-git-ref]
# Resolves a jj revision (or git ref) to an immutable 40-char commit SHA,
# pushes it to the NFS bare mirror (/data/shared/nedo-mirror.git),
# and materializes an immutable checkout at /data/shared/checkouts/<short_sha>.
# With --snapshot, packages uncommitted/untracked (non-ignored) edits into an
# ephemeral commit object using a temporary GIT_INDEX_FILE without touching the
# working tree, staging area, or HEAD — enabling dirty-worktree cluster runs.
# Prints the remote checkout path (or resolved FULL_SHA with --resolve-only) on stdout.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RESOLVE_ONLY=0
SNAPSHOT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --resolve-only)
      RESOLVE_ONLY=1
      shift
      ;;
    --snapshot)
      SNAPSHOT=1
      shift
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done
REF="${1:-HEAD}"
HOST="${NEDO_SYNC_HOST:-gpu-130}"
CLUSTER_HOSTS="${NEDO_CLUSTER_HOSTS:-gpu-130 gpu-131 gpu-133}"
MIRROR="/data/shared/nedo-mirror.git"
CHECKOUT_BASE="/data/shared/checkouts"

cd "$REPO_ROOT"

_make_git_snapshot() {
  local base_ref="$1"
  local base_sha
  base_sha="$(git rev-parse "$base_ref")"
  if [ "$base_ref" != "HEAD" ] || [ -z "$(git status --porcelain)" ]; then
    echo "$base_sha"
    return 0
  fi
  local tmp_idx
  tmp_idx="$(mktemp "${TMPDIR:-/tmp}/nedo-sync-index.XXXXXX")"
  trap 'rm -f "${tmp_idx:-}"' RETURN
  rm -f "$tmp_idx"
  GIT_INDEX_FILE="$tmp_idx" git read-tree "$base_sha"
  GIT_INDEX_FILE="$tmp_idx" git add -A -- .
  local tree_sha
  tree_sha="$(GIT_INDEX_FILE="$tmp_idx" git write-tree)"
  rm -f "$tmp_idx"
  local base_tree
  base_tree="$(git rev-parse "${base_sha}^{tree}")"
  if [ "$tree_sha" = "$base_tree" ]; then
    echo "$base_sha"
    return 0
  fi
  local base_date
  base_date="$(git show -s --format=%cd --date=raw "$base_sha")"
  GIT_AUTHOR_NAME="${GIT_AUTHOR_NAME:-nedo-snapshot}" \
  GIT_AUTHOR_EMAIL="${GIT_AUTHOR_EMAIL:-snapshot@nedo.local}" \
  GIT_AUTHOR_DATE="$base_date" \
  GIT_COMMITTER_NAME="${GIT_COMMITTER_NAME:-nedo-snapshot}" \
  GIT_COMMITTER_EMAIL="${GIT_COMMITTER_EMAIL:-snapshot@nedo.local}" \
  GIT_COMMITTER_DATE="$base_date" \
    git commit-tree "$tree_sha" -p "$base_sha" -m "nedo-snapshot (ephemeral dirty worktree)"
}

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
      if [ -z "$AT_DESC" ] && [ "$SNAPSHOT" -eq 0 ]; then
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
  if [ "$SNAPSHOT" -eq 1 ]; then
    FULL_SHA="$(_make_git_snapshot "$REF")"
    SHORT_SHA="${FULL_SHA:0:10}"
  else
    FULL_SHA="$(git rev-parse "$REF")"
    SHORT_SHA="$(git rev-parse --short=10 "$FULL_SHA")"
    if ! git diff-index --quiet HEAD --; then
      echo "WARNING: working tree has uncommitted changes; syncing committed SHA $SHORT_SHA" >&2
    fi
  fi
fi

if [ "$RESOLVE_ONLY" -eq 1 ]; then
  echo "$FULL_SHA"
  exit 0
fi

if [ "$REF" = "HEAD" ] && [ "$SNAPSHOT" -eq 0 ] && [ "${NEDO_ALLOW_STALE_MAIN:-0}" != "1" ]; then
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

# Independent local launchers may try to publish the same ref for the first
# time. Serialize just that checkout across worktrees, before any remote I/O.
COMMON_DIR="$(git ${GIT_DIR_ARG[@]+"${GIT_DIR_ARG[@]}"} rev-parse --git-common-dir)"
mkdir -p "$COMMON_DIR/nedo-sync"
exec {publish_lock}>"$COMMON_DIR/nedo-sync/$SHORT_SHA"
flock -x "$publish_lock"

ssh -o ConnectTimeout=10 "$HOST" "mkdir -p '$CHECKOUT_BASE' && if [ ! -d '$MIRROR' ]; then git init --bare '$MIRROR' >/dev/null; fi"

# Push exact commit object to NFS bare mirror over SSH
git ${GIT_DIR_ARG[@]+"${GIT_DIR_ARG[@]}"} push --quiet --force "ssh://${HOST}${MIRROR}" "${FULL_SHA}:refs/heads/sha-${SHORT_SHA}"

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
exec {publish_lock}>&-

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
