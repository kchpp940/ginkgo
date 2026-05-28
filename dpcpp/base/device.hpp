// SPDX-FileCopyrightText: 2017 - 2024 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_DPCPP_BASE_DEVICE_HPP_
#define GKO_DPCPP_BASE_DEVICE_HPP_

#if !defined(GKO_INTERNAL)
#error 
    "This header is internal to the Ginkgo DPCPP backend and must not be included "
    "by external code or other backend modules."
#endif



#include <ginkgo/core/base/executor.hpp>


namespace gko {
namespace kernels {
namespace dpcpp {


/** calls delete on the given event. */
void destroy_event(sycl::event* event);


std::string get_device_name(int device_id);


}  // namespace dpcpp
}  // namespace kernels
}  // namespace gko


#endif  // GKO_DPCPP_BASE_DEVICE_HPP_
