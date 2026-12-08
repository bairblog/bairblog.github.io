# BAIR Blog agent rules

## Production PRs must hide unpublished posts

When preparing a PR targeting `production`, exclude every unpublished or
unapproved candidate from the production site. Keep those posts
`published: false` unless their release has been explicitly approved in the
current task or conversation. Staging may show them with `--unpublished`.

- Build the proposed production state with
  `JEKYLL_ENV=production bundle exec jekyll build --config _config.yml,_config.production.yml`.
- Keep `unpublished: false` and `future: false` in the production configuration.
  Do not use `--unpublished`, `--drafts`, or `--future` for a production build.
- Before opening or updating the production PR, verify that unpublished
  candidates have no generated article pages and do not appear on the homepage,
  archive, RSS feed, or sitemap. `visible: false` alone is insufficient because
  it does not prevent direct article URLs or feed entries.
- State the production exclusion check and its result in the PR description.
  Preserve unpublished source files for future editing; do not delete them to
  hide them from production.

## No AI co-authors

Never list Cursor, Claude, Codex, Anthropic, OpenAI, or any AI tool as a
commit/PR author or co-author.

- Do not add `Co-authored-by:` trailers for AI tools.
- Do not add `Made-with:` or `Generated-by:` attribution trailers.
- Do not use `git commit --trailer` for AI attribution.
- Keep the human `user.name` / `user.email` as author and committer.
