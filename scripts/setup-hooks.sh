#!/usr/bin/env bash
# Run once per clone: turns on the master soft protection (.githooks/pre-push).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
chmod +x .githooks/*
git config core.hooksPath .githooks
echo "Hooks on: $(git config core.hooksPath)"
