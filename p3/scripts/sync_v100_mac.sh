#!/usr/bin/env bash
# Run on the Mac when checking a V100 experiment.
set -euo pipefail
cd "$(dirname "$0")/../.."
branch=codex/project3-v100-phase0-4
[[ "$(git branch --show-current)" == "$branch" ]]
[[ "$(git remote get-url origin)" == git@github.com:Lsland0808/KuaiSearch.git ]]
[[ -z "$(git status --porcelain)" ]] || { echo "Mac has local changes" >&2; exit 1; }
git fetch origin "$branch"
remote=$(git rev-parse FETCH_HEAD)
server=$(ssh -o BatchMode=yes zgc-v100-2 "cd /root/lixuanlin/project3 && test \"\$(git branch --show-current)\" = '$branch' && git rev-parse HEAD")
[[ "$server" == "$remote" ]] || { echo "Server and GitHub differ. Check pending pushes." >&2; exit 1; }
git merge-base --is-ancestor HEAD "$remote" || { echo "Mac has independent commits" >&2; exit 1; }
git merge --ff-only "$remote"
git rev-parse HEAD
