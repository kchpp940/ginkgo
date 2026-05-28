// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_SOLVER_CB_GMRES_KERNEL_INSTANTIATIONS_HPP_
#define GKO_CORE_SOLVER_CB_GMRES_KERNEL_INSTANTIATIONS_HPP_

#if !defined(GKO_INTERNAL)
#error 
    "This header is internal to Ginkgo and must not be included by external code. "
    "It contains kernel instantiations used exclusively by backend compilation units."
#endif



#include "core/base/kernel_framework.hpp"


GKO_INSTANTIATE_KERNEL(GKO_BACKEND_INSTANTIATE_FOR_EACH_VALUE_TYPE_BASE,
                       GKO_DECLARE_CB_GMRES_INITIALIZE_KERNEL);
GKO_INSTANTIATE_KERNEL(GKO_BACKEND_INSTANTIATE_FOR_EACH_CB_GMRES_TYPE,
                       GKO_DECLARE_CB_GMRES_ARNOLDI_KERNEL);
GKO_INSTANTIATE_KERNEL(GKO_BACKEND_INSTANTIATE_FOR_EACH_CB_GMRES_TYPE,
                       GKO_DECLARE_CB_GMRES_RESTART_KERNEL);
GKO_INSTANTIATE_KERNEL(GKO_BACKEND_INSTANTIATE_FOR_EACH_CB_GMRES_CONST_TYPE,
                       GKO_DECLARE_CB_GMRES_SOLVE_KRYLOV_KERNEL);


#endif  // GKO_CORE_SOLVER_CB_GMRES_KERNEL_INSTANTIATIONS_HPP_
