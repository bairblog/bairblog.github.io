#!/usr/bin/env bash
# Stage and upload BAIR image, video, and embedded-figure assets.
# Usage: bash upload-assets.sh YOUR_EECS_USERNAME
# You can also copy the numbered command blocks into your terminal.
# Permissions follow README.md: group bair-www, mode 775.
set -euo pipefail

# 1. Set your EECS username and locate this checkout.
EECS_USERNAME="${1:-YOUR_EECS_USERNAME}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REMOTE="${EECS_USERNAME}@login.eecs.berkeley.edu"
REMOTE_ROOT="/project/eecs/bair/www-bair"

if [[ "$EECS_USERNAME" == "YOUR_EECS_USERNAME" ]] ||
   [[ ! "$EECS_USERNAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
  echo "Usage: bash upload-assets.sh YOUR_EECS_USERNAME" >&2
  exit 1
fi

# STAGE_ROOT can point to a previously prepared upload. Otherwise make a fresh
# snapshot from this checkout. All site media now uses /static/blog/ URLs.
if [[ -z "${STAGE_ROOT:-}" ]]; then
  STAGE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/bair-assets-upload.XXXXXX")"
  mkdir -p "$STAGE_ROOT/static/blog"
  rsync -a --exclude='.DS_Store' "$SCRIPT_DIR/assets/" "$STAGE_ROOT/static/blog/"
fi
if [[ ! -d "$STAGE_ROOT/static/blog" ]]; then
  echo "Missing staged directory: $STAGE_ROOT/static/blog" >&2
  exit 1
fi

# 2. Only change paths below the shared static/blog directory.
# The NUL-separated list handles spaces in filenames. Keep it outside the upload.
ASSET_MANIFEST="$(mktemp "${TMPDIR:-/tmp}/bair-upload-paths.XXXXXX")"
(
  cd "$STAGE_ROOT"
  find static/blog -mindepth 1 \( -type d -o -type f \) -print0
) > "$ASSET_MANIFEST"
if [[ ! -s "$ASSET_MANIFEST" ]]; then
  echo "No assets to upload in $STAGE_ROOT/static/blog" >&2
  exit 1
fi

# 3. Verify group membership, then create the static asset destination.
ssh "$REMOTE" "set -e
  case \" \$(id -nG) \" in
    *' bair-www '*) ;;
    *) echo 'Your EECS account must belong to bair-www.' >&2; exit 1 ;;
  esac
  mkdir -p '$REMOTE_ROOT/static/blog'
"

# 4. Upload the static assets. Existing unrelated files are retained.
# Leave remote ownership and permissions alone until the explicit steps below.
rsync -a --progress --no-owner --no-group --no-perms --omit-dir-times \
  "$STAGE_ROOT/static/blog/" "$REMOTE:$REMOTE_ROOT/static/blog/"

# 5. Set the documented editorial group only where it differs. A file owned
# by another editor needs no chgrp when its group is already correct.
# -prune prevents traversal beyond the exact paths in the upload manifest.
ssh "$REMOTE" "cd '$REMOTE_ROOT' && xargs -0 sh -c 'find \"\$@\" -prune ! -group bair-www -exec chgrp bair-www {} +' sh" < "$ASSET_MANIFEST"

# 6. Set the documented permissions on those same files and directories.
# Includes asset directories, so readers can traverse them and editors can write.
ssh "$REMOTE" "cd '$REMOTE_ROOT' && xargs -0 sh -c 'find \"\$@\" -prune ! -perm 775 -exec chmod 775 {} +' sh" < "$ASSET_MANIFEST"

# 7. Show the resulting asset-root permissions.
ssh "$REMOTE" "ls -ld '$REMOTE_ROOT/static/blog'"

echo "Asset upload and permission changes complete."
echo "Uploaded-path manifest: $ASSET_MANIFEST"
