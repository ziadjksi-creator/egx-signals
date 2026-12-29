#!/usr/bin/env bash
# 2.94.0: the models that are trained again every day live on the branch `models`, which holds ONE commit and is replaced each time.
# On main every retrain added about 4.5 MB to the history for ever (33 retrains in the last week of December 2026).
# Main keeps a copy that is refreshed once a week (data/models_main.txt): it is what a run falls back to when the branch cannot be read.
#   scripts/models.sh save FILE...   push them as the branch's only commit; prints the files main should take too (once a week, else nothing)
#   scripts/models.sh load           put the branch's files over the copy in the working tree
set -u
cmd="$1"; shift
mark=data/models_main.txt
if [ "$cmd" = load ]; then
  for i in 1 2 3; do
    if git fetch -q --depth=1 origin +refs/heads/models:refs/models/now; then
      git archive refs/models/now | tar x && { echo "models: $(git log -1 --format=%s refs/models/now)"; exit 0; }
    fi
    sleep $((i * 3))
  done
  echo "::warning::models branch not read: using the copy on main of $(cat $mark 2>/dev/null)"; exit 0
fi
export GIT_INDEX_FILE; GIT_INDEX_FILE="$(mktemp -u)"
have=(); for f in "$@"; do [ -s "$f" ] && have+=("$f"); done
[ ${#have[@]} -gt 0 ] || { echo "no models to save" >&2; exit 1; }
git add -f -- "${have[@]}" && tree="$(git write-tree)" || exit 1
rm -f "$GIT_INDEX_FILE"; unset GIT_INDEX_FILE
who=(-c user.name=signals-bot -c user.email=bot@users.noreply.github.com)
sha="$(git "${who[@]}" commit-tree "$tree" -m "models of $(date -u +%Y-%m-%dT%H:%MZ)")" || exit 1
ok=""; for i in 1 2 3 4; do git push -q -f origin "$sha:refs/heads/models" >&2 && { ok=1; break; }; sleep $((i * 4)); done
age=$(( ( $(date -u +%s) - $(date -u -d "$(cat $mark 2>/dev/null || echo 2000-01-01)" +%s) ) / 86400 ))
if [ -z "$ok" ] || [ "$age" -ge 7 ]; then   # the branch refused: main takes them, as before, so tonight's run has the new ones
  date -u +%Y-%m-%d > "$mark"; echo "${have[@]} $mark"
fi
