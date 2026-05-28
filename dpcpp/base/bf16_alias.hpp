// SPDX-FileCopyrightText: 2025 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_DPCPP_BASE_BF16_ALIAS_HPP_
#define GKO_DPCPP_BASE_BF16_ALIAS_HPP_

#if !defined(GKO_INTERNAL)
#error 
    "This header is internal to the Ginkgo DPCPP backend and must not be included "
    "by external code or other backend modules."
#endif


#include <sycl/ext/oneapi/bfloat16.hpp>

namespace gko {


using vendor_bf16 = sycl::ext::oneapi::bfloat16;


}


#endif  // GKO_DPCPP_BASE_BF16_ALIAS_HPP_
