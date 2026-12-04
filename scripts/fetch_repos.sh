#!/usr/bin/env bash
# Clone the pinned repositories into data/repos/<name> at the commits in repoqa/repos.py.
#
# Usage: scripts/fetch_repos.sh [name ...]     (default: every repo in REPOS)
# Safe to re-run: a repo already at its pinned commit is left alone.
set -euo pipefail

cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"

# "name url commit" per line, straight from repos.py
specs=$("$PY" -c '
import sys
from repoqa.repos import REPOS
names = sys.argv[1:] or list(REPOS)
for n in names:
    if n not in REPOS:
        sys.exit(f"unknown repo {n!r}; known: {sorted(REPOS)}")
    print(n, REPOS[n]["url"], REPOS[n]["commit"])
' "$@")

while read -r name url commit; do
    dest="data/repos/$name"
    if [ -d "$dest/.git" ] && [ "$(git -C "$dest" rev-parse HEAD)" = "$commit" ]; then
        echo "$name: already at ${commit:0:7}"
        continue
    fi
    echo "$name: fetching ${commit:0:7} from $url"
    mkdir -p "$dest"
    git -C "$dest" init -q
    git -C "$dest" remote remove origin 2>/dev/null || true
    git -C "$dest" remote add origin "$url"
    git -C "$dest" fetch -q --depth 1 origin "$commit"
    git -C "$dest" checkout -q --detach FETCH_HEAD
    echo "$name: at $(git -C "$dest" rev-parse --short HEAD)"
done <<< "$specs"
