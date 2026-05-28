// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_BASE_KERNEL_FRAMEWORK_HPP_
#define GKO_CORE_BASE_KERNEL_FRAMEWORK_HPP_


#if !defined(GKO_INTERNAL)
#error \
    "This header is internal to Ginkgo and must not be included by external code. " \
    "It provides the kernel declaration, instantiation, and registry framework " \
    "used exclusively by backend compilation units."
#endif


#include "core/base/kernel_declaration.hpp"
#include "core/base/kernel_instantiation.hpp"
#include "core/base/kernel_registry.hpp"


#endif  // GKO_CORE_BASE_KERNEL_FRAMEWORK_HPP_
