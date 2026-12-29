#!/usr/bin/env bash
#
# gh-release.sh — `make release`: run the release workflow on GitHub and follow it.
#
#   make release                    # next patch after the last tag
#   make release BUMP=minor         # or major
#   make release VERSION=v1.2.3     # exactly this version
#   make release-verify             # build and package; nothing published
#
# The workflow (.github/workflows/release.yml) releases origin/main, so this
# refuses while the checkout has commits that are not pushed.
set -euo pipefail
CDPATH=
cd "$(dirname "${BASH_SOURCE[0]}")/.."

BUMP="${BUMP:-patch}"
VERSION="${VERSION:-}"
VERIFY="${VERIFY:-}"
REPO="$(git remote get-url origin | sed -E 's#.*github\.com[:/]##; s#\.git$##')"

# On a Mac signed in to several GitHub accounts, act as the repo's owner.
export GH_TOKEN="${GH_TOKEN:-$(gh auth token --user "${REPO%%/*}" 2>/dev/null || gh auth token)}"

# Checked before anything is started: an older gh doesn't say which run it started.
read -r major minor < <(gh --version | sed -nE 's/^gh version ([0-9]+)\.([0-9]+).*/\1 \2/p') || true
if [[ -z "${minor:-}" ]] || (( major < 2 || (major == 2 && minor < 87) )); then
  echo "error: gh 2.87 or later required (brew upgrade gh)" >&2
  exit 1
fi

git fetch --quiet origin main
if [[ -n "$(git rev-list origin/main..HEAD)" ]]; then
  echo "error: unpushed commits on $(git branch --show-current): the release builds origin/main, push first" >&2
  exit 1
fi

ARGS=(-f bump="$BUMP" -f version="$VERSION" -f verify="$([[ -n "$VERIFY" ]] && echo true || echo false)")
again="Look at that run before starting another: if it published, a second one releases the next version."
# gh names the run it started. Looking for the newest one instead could find another,
# such as a verification started at the same moment, and report its result.
started="$(gh workflow run release -R "$REPO" --ref main "${ARGS[@]}" 2>&1)" || { echo "$started" >&2; exit 1; }
run="$(sed -nE 's#.*/actions/runs/([0-9]+).*#\1#p' <<<"$started" | head -1)"
[[ -n "$run" ]] || { echo "error: the release was started, but this gh doesn't say which run it is: update gh, and see gh run list -R $REPO -w release" >&2; echo "$again" >&2; exit 1; }

echo "==> https://github.com/$REPO/actions/runs/$run"
status=0
gh run watch "$run" -R "$REPO" --exit-status --interval 15 >/dev/null || status=$?
gh run view "$run" -R "$REPO" --log 2>/dev/null \
  | awk -F'\t' '$2 == "Release" { sub(/^[^ ]+ /, "", $3); if ($3 ~ /^(==>|✓|error:|WARNING)/) print $3 }' || true
if [[ "$status" -ne 0 ]]; then
  echo "error: release run failed, or gh lost sight of it: gh run view $run -R $REPO --log-failed" >&2
  echo "$again" >&2
  exit "$status"
fi
git fetch --quiet --tags origin
