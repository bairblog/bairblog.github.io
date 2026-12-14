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
make pbuild

printf 'Uploading to %s:%s/ ...\n' "$REMOTE" "$DESTINATION"
scp -r _site/* "$REMOTE:$DESTINATION/"

# Limit permission changes to the uploaded paths owned by this account.
# The shared blog root and other editors' files may reject chmod.
printf 'Applying group bair-www and mode 775 to your uploaded paths...\n'
if ! (cd _site && find . -mindepth 1 ! -path './.*' \( -type d -o -type f \) -print0) |
  ssh "$REMOTE" "cd '$DESTINATION' && xargs -0 -r sh -c '
    find \"\$@\" -prune ! -type l -user \"\$(id -un)\" ! -group bair-www -exec chgrp bair-www {} + &&
    find \"\$@\" -prune ! -type l -user \"\$(id -un)\" ! -perm 775 -exec chmod 775 {} +
  ' sh"; then
  printf 'ERROR: site uploaded, but permissions did not complete. Review the errors above.\n' >&2
  exit 1
fi

printf 'Done: site uploaded and permissions applied to paths you own.\n'
