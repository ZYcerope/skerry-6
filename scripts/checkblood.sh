#!/usr/bin/env bash
set -uo pipefail

if ! command -v blood >/dev/null 2>&1; then
  echo "experimental-status=skipped reason=blood-compiler-not-installed pinned-version=0.0.26"
  exit 0
fi

version="$(blood --version 2>/dev/null || echo unknown)"
if [[ "$version" != *"0.0.26"* ]]; then
  echo "experimental-status=failed reason=compiler-version-mismatch found=$version expected=0.0.26"
  exit 1
fi

timeout 20 blood test experiments/bloodmanifest/tests/validation.blood
status=$?
if [[ $status -ne 0 ]]; then
  echo "experimental-status=failed reason=test-failure exit=$status"
  exit 1
fi
echo "experimental-status=passed"
