// Copyright (c) 2017, Lawrence Livermore National Security, LLC. Produced at
// the Lawrence Livermore National Laboratory.
// LLNL-CODE-743438
// All rights reserved.
// This file is part of MGmol. For details, see https://github.com/llnl/mgmol.
// Please also read this link https://github.com/llnl/mgmol/LICENSE
#ifndef MGMOL_SimpleRestartedDavidson_H
#define MGMOL_SimpleRestartedDavidson_H

#include "ProjectedMatrices2N.h"
#include "Timer.h"

class Ions;
template <class OrbitalsType>
class Hamiltonian;
template <class OrbitalsType>
class MGmol;

template <class OrbitalsType, class MatrixType>
class SimpleRestartedDavidson
{
private:
    std::ostream& os_;

    Ions& ions_;

    Hamiltonian<OrbitalsType>* hamiltonian_;

    int history_length_;
    std::vector<double> eval_history_;

    MGmol<OrbitalsType>* mgmol_strategy_;

    double de_old_;
    double de_;

    int numst_;
    std::unique_ptr<MatrixType> work2N_;
    std::unique_ptr<ProjectedMatrices2N<MatrixType>> proj_mat2N_;

    static Timer solve_tm_;
    static Timer target_tm_;

    int checkConvergence(const double e0, const int it, const double tol);
    double evaluateDerivative(
        MatrixType& dm2Ninit, MatrixType& delta_dm, const double ts0);
    void solveEigenproblem(const MatrixType& h11, const MatrixType& h12,
        const MatrixType& h21, const MatrixType& h22, const MatrixType& s11,
        const MatrixType& s22, MatrixType& target);

public:
    SimpleRestartedDavidson(std::ostream& os, Ions& ions,
        Hamiltonian<OrbitalsType>* hamiltonian,
        MGmol<OrbitalsType>* mgmol_strategy,
        const std::vector<std::vector<int>>& global_indexes,
        const bool with_spin);
    ~SimpleRestartedDavidson() {};

    int solve(OrbitalsType& orbitals, OrbitalsType& work_orbitals);

    static void printTimers(std::ostream&);
};

#endif
