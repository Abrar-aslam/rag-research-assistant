#!/usr/bin/env bash
# Publish the current commit to a Hugging Face Space (Docker).
# Usage: deploy/push_hf.sh <hf-username>/<space-name>
# Git asks for a login: use your HF username and a WRITE access token as the password.
set -euo pipefail
SPACE="${1:?usage: deploy/push_hf.sh <username>/<space-name>}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

git -C "$ROOT" archive HEAD | tar -x -C "$TMP"
cat "$ROOT/deploy/hf-front-matter.yml" "$ROOT/README.md" > "$TMP/README.md"
cd "$TMP"
git init -q -b main
git add -A
git -c user.name="deploy" -c user.email="deploy@localhost" commit -qm "Deploy"
git push -f "https://huggingface.co/spaces/$SPACE" main
echo "Pushed. Build logs: https://huggingface.co/spaces/$SPACE"
