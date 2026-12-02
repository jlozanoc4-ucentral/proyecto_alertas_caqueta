#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec python -m gunicorn --bind 0.0.0.0:8000 --workers 1 --threads 2 --timeout 180 --access-logfile - --error-logfile - app:server
