// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_SOLVER_IR_KERNEL_INSTANTIATIONS_HPP_
#define GKO_CORE_SOLVER_IR_KERNEL_INSTANTIATIONS_HPP_

#if !defined(GKO_INTERNAL)
#error 
    "This header is internal to Ginkgo and must not be included by external code. "
    "It contains kernel instantiations used exclusively by backend compilation units."
#endif



#include "core/base/kernel_framework.hpp"


/**
 * @file ir_kernel_instantiations.hpp
 *
 * @brief Unified kernel instantiation registry for the ir solver module.
 */

GKO_INSTANTIATE_KERNEL(GKO_BACKEND_INSTANTIATE_FOR_EACH_VALUE_TYPE,
                       GKO_DECLARE_IR_INITIALIZE_KERNEL);

#endif  // GKO_CORE_SOLVER_IR_KERNEL_INSTANTIATIONS_HPP_
