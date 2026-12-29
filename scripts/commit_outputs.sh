#!/usr/bin/env bash
# Commit generated files on top of the LATEST main, whatever commit this run started from.
# A run checks out its triggering commit; if another bot commit landed meanwhile, a plain
# `git pull --rebase` conflicts on the same generated files. These outputs are fresh, so they win.
# Usage: scripts/commit_outputs.sh "commit message" file_or_dir...
set -u
msg="$1"; shift
tmp="$(mktemp -d)"
for f in "$@"; do [ -e "$f" ] && mkdir -p "$tmp/$(dirname "$f")" && cp -r "$f" "$tmp/$(dirname "$f")/"; done
git config user.name "signals-bot"
git config user.email "bot@users.noreply.github.com"
for i in 1 2 3 4 5; do
  git fetch -q origin main && git reset -q --hard origin/main || { sleep 5; continue; }
  cp -r "$tmp"/. .
  # 2.97.0: a record may grow, never shrink; a broken file never replaces a whole one (tools/ledger_guard.py)
  python3 tools/ledger_guard.py "$@" || echo "::warning::ledger guard did not run"
  # only paths that exist: one missing file (e.g. the live-room file, written only during the session) made
  # `git add` refuse ALL of them, so whole runs were silently lost as "nothing to commit"
  present=(); for f in "$@"; do [ -e "$f" ] && present+=("$f"); done
  [ ${#present[@]} -gt 0 ] && git add -- "${present[@]}"
  [ -e docs/guard.json ] && git add -- docs/guard.json
  git diff --cached --quiet && { echo "nothing to commit"; exit 0; }
  git commit -q -m "$msg" && git push -q origin HEAD:main && { echo "pushed: $msg"; exit 0; }
  sleep $((i * 4))
done
echo "::error::could not push $msg"; exit 1
