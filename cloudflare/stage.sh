#!/bin/sh
# Copies docs/ into .cf-site/ as GitHub Pages serves it, plus _headers with a
# UTF-8 charset rule for every text file (Cloudflare omits the charset).
set -eu
cd "$(dirname "$0")/.."
python3 tools/build_zh_home.py   # docs/zh/index.html from docs/index.html
rm -rf .cf-site
mkdir .cf-site
rsync -a --exclude .nojekyll --exclude .DS_Store docs/ .cf-site/
cp cloudflare/_headers .cf-site/
(cd .cf-site && find . -type f \( -name '*.txt' -o -name '*.md' \) | sed 's|^\.||' | sort) | while read -r f; do
  case "$f" in *.md) t=text/markdown ;; *) t=text/plain ;; esac
  printf '\n%s\n  Content-Type: %s; charset=utf-8\n' "$f" "$t" >> .cf-site/_headers
done
