// Copyright (c) 2017, Lawrence Livermore National Security, LLC and
// UT-Battelle, LLC.
// Produced at the Lawrence Livermore National Laboratory and the Oak Ridge
// National Laboratory.
// LLNL-CODE-743438
// All rights reserved.
// This file is part of MGmol. For details, see https://github.com/llnl/mgmol.
// Please also read this link https://github.com/llnl/mgmol/LICENSE

#include "OrbitalsExtrapolationOrder2.h"
#include "Control.h"
#include "ExtendedGridOrbitals.h"
#include "LocGridOrbitals.h"
#include "ProjectedMatrices.h"
#include "ReplicatedMatrix.h"

#ifdef MGMOL_USE_SCALAPACK
#include "DistMatrixTools.h"
#endif

// Align orbitalss1 with orbitals2 using a Procrustes transform
// computed with matrices of type MatrixType
template <class OrbitalsType, class MatrixType>
static void alignOrbitals(OrbitalsType& orbitals1, OrbitalsType& orbitals2)
{
    const int numst = orbitals2.numst();

    MatrixType matQ("Q", numst, numst);
    orbitals1.computeGram(orbitals2, matQ);

    MatrixType yyt("yyt", numst, numst);
    getProcrustesTransform(matQ, yyt);

    orbitals1.multiply_by_matrix(matQ, 0., orbitals1);
    orbitals1.axpy((ORBDTYPE)-1., orbitals2);
    // note (jlf 11/25/26): following line does not seem to help. To be
    // investigated
    // orbitals1.multiply_by_matrix(yyt, 0., orbitals1);
}

template <class OrbitalsType>
void OrbitalsExtrapolationOrder2<OrbitalsType>::extrapolate_orbitals(
    OrbitalsType** orbitals, OrbitalsType* new_orbitals)
{
    assert(new_orbitals);

    Control& ct = *(Control::instance());

    // the alignment of the orbitals needs dense matrices, of the type
    // selected at runtime for the projected matrices
    bool use_replicated_proj_mat = false;
#ifdef MGMOL_USE_SCALAPACK
    bool use_dist_proj_mat = false;
#endif
    if (ct.OuterSolver() != OuterSolverType::ABPG
        && ct.OuterSolver() != OuterSolverType::NLCG)
    {
        ProjectedMatricesInterface* proj_matrices
            = (*orbitals)->getProjMatrices();
        if (dynamic_cast<ProjectedMatrices<ReplicatedMatrix>*>(proj_matrices))
            use_replicated_proj_mat = true;
#ifdef MGMOL_USE_SCALAPACK
        if (dynamic_cast<
                ProjectedMatrices<dist_matrix::DistMatrix<DISTMATDTYPE>>*>(
                proj_matrices))
            use_dist_proj_mat = true;
#endif
    }

    new_orbitals->assign(**orbitals);

    // do the extrapolation if previous orbitals exist (not at first step)
    if (OrbitalsExtrapolation<OrbitalsType>::orbitals_minus1_ != nullptr)
    {
        OrbitalsType* orbitals_minus1
            = OrbitalsExtrapolation<OrbitalsType>::orbitals_minus1_;
        if (ct.verbose > 0 && onpe0)
            (*MPIdata::sout) << "Extrapolate orbitals order 2..." << std::endl;

        // align orbitals_minus1_ with new_orbitals
        if (use_replicated_proj_mat)
        {
            alignOrbitals<OrbitalsType, ReplicatedMatrix>(
                *orbitals_minus1, *new_orbitals);
        }
#ifdef MGMOL_USE_SCALAPACK
        else if (use_dist_proj_mat)
        {
            alignOrbitals<OrbitalsType, dist_matrix::DistMatrix<DISTMATDTYPE>>(
                *orbitals_minus1, *new_orbitals);
        }
#endif
        else // no alignment
        {
            new_orbitals->scal(2.);
        }
        new_orbitals->axpy((ORBDTYPE)-1., *orbitals_minus1);

        delete orbitals_minus1;
    }

    // save data for next extrapolation
    if (ct.verbose > 1 && onpe0)
        (*MPIdata::sout) << "Set orbitals_minus1_ to values of orbitals"
                         << std::endl;
    OrbitalsExtrapolation<OrbitalsType>::orbitals_minus1_ = *orbitals;

    *orbitals = new_orbitals;

    (*orbitals)->incrementIterativeIndex();

    if (ct.isLocMode())
    {
        (*orbitals)->normalize();
        (*orbitals)->applyMask();
    }
    else
    {
        // DM (if not recomputed from scratch)
        // is consistant with orthonormal set of orbitals...
        if (ct.fullyOccupied()) (*orbitals)->orthonormalizeLoewdin();
    }
}

template class OrbitalsExtrapolationOrder2<LocGridOrbitals<ORBDTYPE>>;
template class OrbitalsExtrapolationOrder2<ExtendedGridOrbitals<ORBDTYPE>>;
