#!/usr/bin/env bash
# Build locally, upload the site, and apply the README's server permissions.
set -euo pipefail
export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8

usage() {
  printf 'Usage: bash server_push.sh EECS_USERNAME\n'
  printf 'Example: bash server_push.sh ckwolfe\n'
}

if [[ $# -eq 1 && ( "$1" == --help || "$1" == -h ) ]]; then
  usage
  exit 0
fi
if [[ $# -ne 1 ]]; then
  usage >&2
  exit 1
fi
USERNAME="$1"
if [[ ! "$USERNAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
  printf 'ERROR: invalid EECS username.\n' >&2
  exit 1
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
REMOTE="$USERNAME@login.eecs.berkeley.edu"
DESTINATION=/project/eecs/bair/www-bair/blog

printf 'Building the production site...\n'
JEKYLL_ENV=production bundle exec jekyll build --config _config.yml,_config.production.yml

printf 'Uploading to %s:%s/ ...\n' "$REMOTE" "$DESTINATION"
scp -r _site/* "$REMOTE:$DESTINATION/"

printf 'Applying group bair-www and mode 775...\n'
if ! ssh "$REMOTE" "cd '$DESTINATION' && chgrp -R bair-www . && chmod -R 775 ."; then
  printf 'ERROR: site uploaded, but permissions did not complete. Review the errors above.\n' >&2
  exit 1
fi

printf 'Done: site uploaded and permissions applied.\n'
