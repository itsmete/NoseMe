#!/usr/bin/env bash
# Start the agent bus. The token lives in ~/.config/noseme/agentbus.env (mode 600, never committed).
# First run creates that file with a fresh random token. Stop the bus with Ctrl-C in this terminal.
set -euo pipefail
env_file="${AGENTBUS_ENV_FILE:-$HOME/.config/noseme/agentbus.env}"
if [ ! -f "$env_file" ]; then
  mkdir -p "$(dirname "$env_file")"
  (umask 077 && python3 -c 'import secrets; print("AGENTBUS_TOKEN=" + secrets.token_urlsafe(32))' > "$env_file")
  echo "Created $env_file with a new token. Share it with TM by a private channel, not by the bus." >&2
fi
set -a
. "$env_file"
set +a
exec python3 "$(dirname "$(readlink -f "$0")")/server.py"
