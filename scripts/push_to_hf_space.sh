#!/usr/bin/env bash
# Copy the server and web app into your Hugging Face Space and push.
#
# First, on huggingface.co: New Space -> SDK "Docker" -> "Blank", name it e.g. lenscam.
# In the Space's Settings -> "Variables and secrets", add the secret GEMINI_API_KEY.
#
# Then run:   ./scripts/push_to_hf_space.sh <your-hf-username> [space-name]
# Git asks for your Hugging Face username and an access token (with write access) as the password.
set -euo pipefail

user="${1:?usage: $0 <hf-username> [space-name]}"
space="${2:-lenscam}"
repo_root="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

git clone "https://huggingface.co/spaces/${user}/${space}" "$work/space"
cd "$work/space"
find . -mindepth 1 -maxdepth 1 ! -name .git ! -name .gitattributes -exec rm -rf {} +
cp -r "$repo_root/app" "$repo_root/web" "$repo_root/Dockerfile" "$repo_root/requirements.txt" "$repo_root/.dockerignore" .
cp "$repo_root/deploy/hf_space_README.md" README.md
find . -name __pycache__ -type d -prune -exec rm -rf {} +

git add -A
if git diff --cached --quiet; then
  echo "The Space is already up to date."
  exit 0
fi
git commit -m "Deploy LensCam from $(cd "$repo_root" && git rev-parse --short HEAD 2>/dev/null || echo local)"
git push
echo "Pushed. The Space builds in a few minutes: https://huggingface.co/spaces/${user}/${space}"
