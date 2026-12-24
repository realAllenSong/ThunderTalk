# Cloudflare

The site in `docs/` is also served from Cloudflare, on the Worker `thundertalk`
(static assets only, no server code), at thundertalk.entropinia.com. GitHub
Pages still publishes `docs/` from `main` and stays as the fallback.

- `stage.sh` copies `docs/` into `.cf-site/` as Pages serves it, plus `_headers`.
- `docs/zh/index.html` is the home page in Chinese, written from `docs/index.html` by
  `python3 tools/build_zh_home.py`. Run it after editing the home page (a test checks, and `stage.sh` runs it too).
- `wrangler.jsonc`: `auto-trailing-slash` serves `guides/x/index.html` at
  `/guides/x/` like Pages; unknown paths get a plain 404.
- `.github/workflows/cloudflare.yml` deploys on every push to `main` that
  touches `docs/` or `cloudflare/`. It needs the repo secret
  `CLOUDFLARE_API_TOKEN` (account token, Workers Scripts: Edit).

Local preview: `cloudflare/stage.sh && npx wrangler@4 dev --config cloudflare/wrangler.jsonc`.
