// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_DISTRIBUTED_INDEX_MAP_KERNEL_INSTANTIATIONS_HPP_
#define GKO_CORE_DISTRIBUTED_INDEX_MAP_KERNEL_INSTANTIATIONS_HPP_

#if !defined(GKO_INTERNAL)
#error 
    "This header is internal to Ginkgo and must not be included by external code. "
    "It contains kernel instantiations used exclusively by backend compilation units."
#endif



#include "core/base/kernel_framework.hpp"


GKO_INSTANTIATE_KERNEL(GKO_BACKEND_INSTANTIATE_FOR_EACH_LOCAL_GLOBAL_INDEX_TYPE,
                       GKO_DECLARE_INDEX_MAP_BUILD_MAPPING);
GKO_INSTANTIATE_KERNEL(GKO_BACKEND_INSTANTIATE_FOR_EACH_LOCAL_GLOBAL_INDEX_TYPE,
                       GKO_DECLARE_INDEX_MAP_MAP_TO_LOCAL);
GKO_INSTANTIATE_KERNEL(GKO_BACKEND_INSTANTIATE_FOR_EACH_LOCAL_GLOBAL_INDEX_TYPE,
                       GKO_DECLARE_INDEX_MAP_MAP_TO_GLOBAL);


#endif  // GKO_CORE_DISTRIBUTED_INDEX_MAP_KERNEL_INSTANTIATIONS_HPP_
