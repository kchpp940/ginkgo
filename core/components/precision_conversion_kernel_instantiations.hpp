// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_COMPONENTS_PRECISION_CONVERSION_KERNEL_INSTANTIATIONS_HPP_
#define GKO_CORE_COMPONENTS_PRECISION_CONVERSION_KERNEL_INSTANTIATIONS_HPP_

#if !defined(GKO_INTERNAL)
#error 
    "This header is internal to Ginkgo and must not be included by external code. "
    "It contains kernel instantiations used exclusively by backend compilation units."
#endif



#include "core/base/kernel_framework.hpp"


GKO_INSTANTIATE_KERNEL(GKO_BACKEND_INSTANTIATE_FOR_EACH_VALUE_CONVERSION,
                       GKO_DECLARE_CONVERT_PRECISION_KERNEL);


#endif  // GKO_CORE_COMPONENTS_PRECISION_CONVERSION_KERNEL_INSTANTIATIONS_HPP_
