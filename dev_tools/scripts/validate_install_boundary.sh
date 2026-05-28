#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
#
# SPDX-License-Identifier: BSD-3-Clause
#
# validate_install_boundary.sh — Verify that the Ginkgo install tree contains
# ONLY public headers and no internal headers.
#
# The public install layout is:
#   <prefix>/include/ginkgo/**/*.hpp     <- public API (expected)
#
# Internal headers would appear as top-level directories or files that
# contain GKO_INTERNAL guards / source-relative includes:
#   <prefix>/include/core/**/*.hpp       <- internal kernel declarations
#   <prefix>/include/omp/**/*.hpp        <- internal OMP components
#   etc.
#
# IMPORTANT: "ginkgo/core/" is the PUBLIC API namespace.
#            "core/" (without ginkgo/ prefix) is internal.
#
# Usage:
#   validate_install_boundary.sh <install_include_dir> [--fix]
#
#   --fix   Remove offending files instead of just reporting them.
#
# Exit codes:
#   0  All headers are public-only
#   1  Internal headers were found (and not removed)
#   2  Usage error

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <install_include_dir> [--fix]" >&2
    exit 2
fi

INSTALL_DIR="$1"
FIX_MODE=false
if [[ "${2:-}" == "--fix" ]]; then
    FIX_MODE=true
fi

if [[ ! -d "$INSTALL_DIR" ]]; then
    echo "Error: Install directory '$INSTALL_DIR' does not exist." >&2
    exit 2
fi

VIOLATIONS=0

echo "=== Ginkgo Install Boundary Validation ==="
echo "Checking: $INSTALL_DIR"

# Check 1: No top-level internal directories should exist in the install tree.
for pattern in core omp cuda hip dpcpp common reference devices; do
    if [[ -d "$INSTALL_DIR/$pattern" ]]; then
        echo "  VIOLATION: Internal directory exists: $INSTALL_DIR/$pattern/"
        if [[ "$FIX_MODE" == "true" ]]; then
            rm -rf "$INSTALL_DIR/$pattern"
            echo "    -> Removed"
        fi
        VIOLATIONS=$((VIOLATIONS + 1))
    fi
done

# Check 2: Content-based — scan every installed header for signs that it is
# an internal-only header that should not have been installed.
while IFS= read -r header; do
    rel_path="${header#$INSTALL_DIR}"

    violation=false
    reason=""

    # Check 2a: File contains a GKO_INTERNAL guard (internal-only header)
    if grep -q '#if !defined(GKO_INTERNAL)' "$header" 2>/dev/null; then
        violation=true
        reason="contains GKO_INTERNAL guard (internal-only header)"
    fi

    # Check 2b: File includes kernel_framework.hpp (internal infrastructure)
    if [[ "$violation" == "false" ]]; then
        if grep -q '#include.*core/base/kernel_framework\.hpp' "$header" 2>/dev/null; then
            violation=true
            reason="includes kernel_framework.hpp (internal-only header)"
        fi
    fi

    # Check 2c: File includes internal headers via source-relative paths
    if [[ "$violation" == "false" ]]; then
        if grep -qE '#include "core/|#include "common/|#include "omp/|#include "cuda/|#include "hip/|#include "dpcpp/|#include "reference/|#include "devices/' "$header" 2>/dev/null; then
            violation=true
            reason="includes internal header via source-relative path"
        fi
    fi

    # Check 2d: File resides outside the ginkgo/ namespace directory
    if [[ "$violation" == "false" ]]; then
        # Normalize: strip leading slash for pattern matching
        norm_path="${rel_path#/}"
        case "$norm_path" in
            ginkgo/*)
                ;;
            *)
                violation=true
                reason="installed outside ginkgo/ namespace directory"
                ;;
        esac
    fi

    if [[ "$violation" == "true" ]]; then
        echo "  VIOLATION: $rel_path ($reason)"
        if [[ "$FIX_MODE" == "true" ]]; then
            rm -f "$header"
            echo "    -> Removed"
        fi
        VIOLATIONS=$((VIOLATIONS + 1))
    fi
done < <(find "$INSTALL_DIR" -type f \( -name "*.hpp" -o -name "*.h" -o -name "*.cuh" \))

echo ""
if [[ $VIOLATIONS -gt 0 ]]; then
    if [[ "$FIX_MODE" == "true" ]]; then
        echo "FIXED: $VIOLATIONS violation(s) removed from install tree."
        # Verify after fix
        bash "$0" "$INSTALL_DIR"
        exit $?
    else
        echo "FAILED: $VIOLATIONS violation(s) found in install tree." >&2
        echo "Re-run with --fix to remove them." >&2
        exit 1
    fi
fi

echo "PASSED: No internal headers found in install tree."
exit 0
