// Copyright (c) 2017, Lawrence Livermore National Security, LLC and
// the Lawrence Livermore National Laboratory.
// UT-Battelle, LLC.
// Produced at the Lawrence Livermore National Laboratory and the Oak Ridge
// National Laboratory.
// LLNL-CODE-743438
// All rights reserved.
// This file is part of MGmol. For details, see https://github.com/llnl/mgmol.
// Please also read this link https://github.com/llnl/mgmol/LICENSE

#include "SimpleRestartedDavidson.h"
#include "Control.h"
#include "Electrostatic.h"
#include "Energy.h"
#include "ExtendedGridOrbitals.h"
#include "Hamiltonian.h"
#include "Ions.h"
#include "KBPsiMatrixSparse.h"
#include "LocGridOrbitals.h"
#include "MGmol.h"
#include "Potentials.h"
#include "ProjectedMatrices2N.h"
#include "ReplicatedMatrix.h"
#include "Rho.h"
#include "tools.h"

#include <iomanip>
#include <numeric> // for std::iota

template <class OrbitalsType, class MatrixType>
Timer SimpleRestartedDavidson<OrbitalsType, MatrixType>::solve_tm_(
    "SimpleRestartedDavidson::solve");
template <class OrbitalsType, class MatrixType>
Timer SimpleRestartedDavidson<OrbitalsType, MatrixType>::target_tm_(
    "SimpleRestartedDavidson::target");

template <class OrbitalsType, class MatrixType>
SimpleRestartedDavidson<OrbitalsType, MatrixType>::SimpleRestartedDavidson(
    std::ostream& os, Ions& ions, Hamiltonian<OrbitalsType>* hamiltonian,
    MGmol<OrbitalsType>* mgmol_strategy,
    const std::vector<std::vector<int>>& global_indexes, const bool with_spin)
    : os_(os),
      ions_(ions),
      hamiltonian_(hamiltonian),
      mgmol_strategy_(mgmol_strategy)
{
    Control& ct = *(Control::instance());

    history_length_ = 2;
    eval_history_.resize(history_length_, 100000.);

    numst_ = ct.numst;
    work2N_.reset(new MatrixType("work2N", 2 * numst_, 2 * numst_));

    proj_mat2N_.reset(new ProjectedMatrices2N<MatrixType>(
        2 * numst_, with_spin, ct.occ_width_));
    proj_mat2N_->setup(global_indexes);
}

template <class OrbitalsType, class MatrixType>
int SimpleRestartedDavidson<OrbitalsType, MatrixType>::checkConvergence(
    const double e0, const int it, const double tol)
{
    // save eigenvalues recent history
    for (int i = history_length_ - 1; i > 0; i--)
        eval_history_[i] = eval_history_[i - 1];

    eval_history_[0] = e0;
    de_old_          = de_;
    de_              = fabs(eval_history_[0] - eval_history_[1]);
    double de2       = std::max(de_, de_old_);
    if (onpe0)
    {
        os_ << std::setprecision(12) << std::fixed
            << " Highest computed eigenvalue = " << 0.5 * eval_history_[0]
            << " [Ha]";
        os_ << std::setprecision(2) << std::scientific << ", delta = " << de_
            << std::endl;
    }

    // test if this iteration seems converged
    int retval = 1;
    if (it > 2 && de2 < tol)
    {
        if (onpe0)
            os_ << std::endl
                << std::endl
                << " SimpleRestartedDavidson: convergence achieved..."
                << std::endl;
        retval = 0;
    }
    return retval;
}

template <class OrbitalsType, class MatrixType>
void SimpleRestartedDavidson<OrbitalsType, MatrixType>::solveEigenproblem(
    const MatrixType& h11, const MatrixType& h12, const MatrixType& h21,
    const MatrixType& h22, const MatrixType& s11, const MatrixType& s22,
    MatrixType& target)
{
    target_tm_.start();

    proj_mat2N_->assignBlocksH(h11, h12, h21, h22);
    proj_mat2N_->setHB2H();

    // Build s2N using diagonal blocks s11 and s22
    // assuming s12 = s21 = 0
    // if( onpe0 )os_<<"Build S2N..."<<endl;
    MatrixType s2N("s2N", 2 * numst_, 2 * numst_);
    s2N.assign(s11, 0, 0);
    s2N.assign(s22, numst_, numst_);
    int orbitals_index = 0;
    proj_mat2N_->setGramMatrix(s2N, orbitals_index);

    proj_mat2N_->solveGenEigenProblem(target);

    target_tm_.stop();
}

// update density matrix in 2N x 2N space
template <class OrbitalsType, class MatrixType>
int SimpleRestartedDavidson<OrbitalsType, MatrixType>::solve(
    OrbitalsType& orbitals, OrbitalsType& work_orbitals)
{
    assert(numst_ == static_cast<int>(orbitals.numst()));

    solve_tm_.start();

    int retval = 1; // 0 -> converged

    Control& ct     = *(Control::instance());
    MGmol_MPI& mmpi = *(MGmol_MPI::instance());
    if (onpe0 && ct.verbose > 1)
    {
        os_ << "---------------------------------------------------------------"
            << std::endl;
        os_ << "Update wave functions using SimpleRestartedDavidson..."
            << std::endl;
        os_ << "---------------------------------------------------------------"
            << std::endl;
    }
    // step for numerical derivative

    de_old_ = 100000.;
    de_     = 100000.;

    KBPsiMatrixSparse kbpsi_1(nullptr);
    kbpsi_1.setup(ions_);
    KBPsiMatrixSparse kbpsi_2(nullptr);
    kbpsi_2.setup(ions_);

    MatrixType s11("s11", numst_, numst_);
    MatrixType s22("s22", numst_, numst_);
    s11.identity();
    s22.identity();

    work_orbitals.resetIterativeIndex();

    // orthonormalize initial wave functions to avoid drifting away from
    // orthonormalization over outer iterations (MD or geometry optimization)
    // jlf, 01/02/2021
    if (mmpi.PE0() && ct.verbose > 1)
        os_ << "Orthonormalize wavefunctions at start of "
               "SimpleRestartedDavidson"
            << std::endl;
    orbitals.orthonormalizeLoewdin(false, nullptr, false);

    for (int iteration = 0; iteration <= ct.max_electronic_steps; iteration++)
    {
        if (mmpi.PE0() && ct.verbose > 0)
        {
            os_ << std::endl
                << "### Iteration " << iteration << " ###" << std::endl
                << std::endl;
        }
        OrbitalsType hphi("SimpleRestartedDavidson_hphi", orbitals);

        orbitals.setDataWithGhosts();

        MatrixType h11("h11", numst_, numst_);
        MatrixType h22("h22", numst_, numst_);
        MatrixType h12("h12", numst_, numst_);
        MatrixType h21("h21", numst_, numst_);

        MatrixType h11nl("h11nl", numst_, numst_);
        MatrixType h22nl("h22nl", numst_, numst_);
        MatrixType h12nl("h12nl", numst_, numst_);

        kbpsi_1.computeAll(ions_, orbitals);

        kbpsi_1.computeHvnlMatrix(&kbpsi_1, ions_, h11nl);

        // orbitals are new, so a few things need to recomputed
        ProjectedMatrices<MatrixType>* projmatrices
            = dynamic_cast<ProjectedMatrices<MatrixType>*>(
                orbitals.getProjMatrices());
        assert(projmatrices != nullptr);

        // get H*phi stored in hphi
        // h11 computed at the same time
        mgmol_strategy_->computePrecondResidual(
            orbitals, hphi, work_orbitals, ions_, &kbpsi_1, false, false);

        projmatrices->setHB2H();
        h11 = projmatrices->getH();

        orbitals.projectOut(work_orbitals);
        // normalize first as these vectors can become quite small...
        work_orbitals.normalize();
        work_orbitals.orthonormalizeLoewdin(false, nullptr, false);

        work_orbitals.setDataWithGhosts();
        kbpsi_2.computeAll(ions_, work_orbitals);

        kbpsi_2.computeHvnlMatrix(&kbpsi_2, ions_, h22nl);
        kbpsi_1.computeHvnlMatrix(&kbpsi_2, ions_, h12nl);

        h12 = h12nl;
        h22 = h22nl;

        // compute H*P and store in hphi
        hamiltonian_->applyLocal(numst_, work_orbitals, hphi);

        // update h22, h12 and h21
        if (mmpi.PE0() && ct.verbose > 2)
            os_ << "Update h22, h12 and h21..." << std::endl;
        orbitals.addDotWithNcol2Matrix(hphi, h12);

        work_orbitals.addDotWithNcol2Matrix(hphi, h22);

        h21.transpose(1., h12, 0.);

        // 2N x 2N target...
        MatrixType evect("EigVect", 2 * numst_, 2 * numst_);
        solveEigenproblem(h11, h12, h21, h22, s11, s22, evect);

        if (mmpi.instancePE0() && ct.verbose > 0)
            proj_mat2N_->printEigenvalues(os_);

        // replace orbitals with leftmost numst_ columns of evect
        MatrixType v00("v00", numst_, numst_);
        MatrixType v10("v10", numst_, numst_);
        v00.getsub(evect, numst_, numst_, 0, 0);
        v10.getsub(evect, numst_, numst_, numst_, 0);

        if (mmpi.PE0() && ct.verbose > 2)
            os_ << "Update trial eigenvectors..." << std::endl;
        orbitals.multiply_by_matrix(v00, 0., orbitals);
        work_orbitals.multiply_by_matrix(v10, 1., orbitals);
        orbitals.incrementIterativeIndex();

        const std::vector<double>& eval(proj_mat2N_->getEigenvalues());

        const double tol = 1.e-6;
        retval           = checkConvergence(eval[numst_ - 1], iteration, tol);
        if (retval == 0) break;

    } // loop over wave functions updates

    if (mmpi.PE0())
    {
        proj_mat2N_->printEigenvalues(os_, numst_);
    }

    if (mmpi.PE0() && ct.verbose > 1)
    {
        os_ << "------------------------------------------------------------"
            << std::endl;
        os_ << "End SimpleRestartedDavidson..." << std::endl;
        os_ << "------------------------------------------------------------"
            << std::endl;
    }
    solve_tm_.stop();

    return retval;
}

template <class OrbitalsType, class MatrixType>
void SimpleRestartedDavidson<OrbitalsType, MatrixType>::printTimers(
    std::ostream& os)
{
    solve_tm_.print(os);
    target_tm_.print(os);
}

#ifdef MGMOL_USE_SCALAPACK
template class SimpleRestartedDavidson<ExtendedGridOrbitals<ORBDTYPE>,
    dist_matrix::DistMatrix<DISTMATDTYPE>>;
#endif
template class SimpleRestartedDavidson<ExtendedGridOrbitals<ORBDTYPE>,
    ReplicatedMatrix>;
