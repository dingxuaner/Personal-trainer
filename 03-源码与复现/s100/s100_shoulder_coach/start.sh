#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"
exec 9>"$project_dir/.run.lock"
if ! flock -n 9; then
  echo '推肩服务已在运行。查看：sudo systemctl status s100-shoulder-coach' >&2
  exit 1
fi
exec /usr/bin/python3 -u app.py "$@"
