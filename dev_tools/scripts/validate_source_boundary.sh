#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
#
# SPDX-License-Identifier: BSD-3-Clause
#
# validate_source_boundary.sh — Verify that public headers under include/ginkgo/
# do NOT include any internal headers (core/, common/, omp/, cuda/, hip/, dpcpp/,
# reference/ paths).  Also verify that every internal header that requires
# GKO_INTERNAL has the guard in place.
#
# Usage:
#   validate_source_boundary.sh <source_root>
#
# Exit codes:
#   0  All checks pass
#   1  Boundary violations found
#   2  Usage error

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <source_root>" >&2
    exit 2
fi

SRC_ROOT="$1"
PUBLIC_INCLUDE="${SRC_ROOT}/include/ginkgo"

if [[ ! -d "$PUBLIC_INCLUDE" ]]; then
    echo "Error: Public include directory '$PUBLIC_INCLUDE' does not exist." >&2
    exit 2
fi

FAILED=0

echo "=== Ginkgo Source Boundary Validation ==="
echo ""

# Check 1: Public headers must NOT include internal headers via source-relative paths
echo "Check 1: Public headers must not include internal headers..."
while IFS= read -r header; do
    if grep -qE '#include "(core|common|omp|cuda|hip|dpcpp|reference|devices)/' "$header" 2>/dev/null; then
        rel="${header#${SRC_ROOT}/}"
        echo "  VIOLATION: $rel includes internal header(s):"
        grep -nE '#include "(core|common|omp|cuda|hip|dpcpp|reference|devices)/' "$header"
        FAILED=1
    fi
done < <(find "$PUBLIC_INCLUDE" -type f -name "*.hpp")

# Check 2: All files under core/, common/, omp/, cuda/, hip/, dpcpp/ that are
# NOT test files should have the GKO_INTERNAL guard
echo "Check 2: Internal headers must have GKO_INTERNAL guard..."
for dir in core common omp cuda hip dpcpp reference; do
    if [[ ! -d "${SRC_ROOT}/${dir}" ]]; then
        continue
    fi
    while IFS= read -r header; do
        rel="${header#${SRC_ROOT}/}"
        # Skip test directories
        if [[ "$rel" == *"/test/"* ]]; then
            continue
        fi
        if ! grep -q 'GKO_INTERNAL' "$header" 2>/dev/null; then
            echo "  WARNING: $rel lacks GKO_INTERNAL guard (may be intentional for shared internals)"
        fi
    done < <(find "${SRC_ROOT}/${dir}" -type f \( -name "*.hpp" -o -name "*.cuh" \))
done

# Check 3: kernel_framework.hpp is the sole entry point — no file outside the
# core/base/ directory should directly include kernel_declaration.hpp,
# kernel_instantiation.hpp, or kernel_registry.hpp
echo "Check 3: No file outside core/base/ should directly include kernel_declaration/registry/instantiation..."
while IFS= read -r file; do
    rel="${file#${SRC_ROOT}/}"
    # Skip the framework header itself and the internal implementation files
    case "$rel" in
        core/base/kernel_framework.hpp|core/base/kernel_declaration.hpp|\
        core/base/kernel_instantiation.hpp|core/base/kernel_registry.hpp)
            continue
            ;;
    esac
    if grep -qE '#include "core/base/kernel_(declaration|instantiation|registry)\.hpp"' "$file" 2>/dev/null; then
        echo "  VIOLATION: $rel directly includes a kernel framework header instead of kernel_framework.hpp:"
        grep -nE '#include "core/base/kernel_(declaration|instantiation|registry)\.hpp"' "$file"
        FAILED=1
    fi
done < <(find "${SRC_ROOT}" -type f \( -name "*.hpp" -o -name "*.cpp" -o -name "*.cu" \) \
    ! -path "*/test/*" ! -path "*/build*" ! -path "*/.git/*")

echo ""
if [[ $FAILED -eq 0 ]]; then
    echo "PASSED: All source boundary checks pass."
else
    echo "FAILED: Source boundary violations found." >&2
fi
exit $FAILED
