// Copyright (c) 2017, Lawrence Livermore National Security, LLC and
// UT-Battelle, LLC.
// Produced at the Lawrence Livermore National Laboratory and the Oak Ridge
// National Laboratory.
// LLNL-CODE-743438
// All rights reserved.
// This file is part of MGmol. For details, see https://github.com/llnl/mgmol.
// Please also read this link https://github.com/llnl/mgmol/LICENSE

#include "DistMatrixTools.h"
#include "MGmol_MPI.h"
#include "MatricesBlacsContext.h"

#include <vector>

template <typename DataType>
void getProcrustesTransform(dist_matrix::DistMatrix<DataType>& q)
{
    MGmol_MPI& mmpi = *(MGmol_MPI::instance());

    if (mmpi.instancePE0())
        std::cout << "getProcrustesTransform()" << std::endl;
    MatricesBlacsContext& mbc(MatricesBlacsContext::instance());
    const dist_matrix::BlacsContext& bc = *mbc.bcxt();
    const int nst                       = q.m();
    const DataType tol                  = 0.5;

    dist_matrix::DistMatrix<DataType> u("z", bc, nst, nst);
    dist_matrix::DistMatrix<DataType> vt("vt", bc, nst, nst);

    std::vector<DataType> eigenvalues(nst);

    // SVD on input matrix q to get u and vt
    q.gesvd('V', 'V', eigenvalues, u, vt);
    if (mmpi.instancePE0())
    {
        std::cout << "Procrustes: Small singular values: ";
        for (int i = 0; i < nst; i++)
            if (eigenvalues[i] < tol) std::cout << "  " << eigenvalues[i];
        std::cout << std::endl;
    }

    // output q = u*vt
    q.gemm('n', 'n', 1., u, vt, 0.);
}

// Find
// rotation = arg min_U ||psi*U-phi||_F
// by computing U=(O*O^T)^{-1/2}*O
template <typename DataType>
void getAlignFrobeniusTransform(dist_matrix::DistMatrix<DataType>& omatrix,
    dist_matrix::DistMatrix<DataType>& rotation)
{
    MatricesBlacsContext& mbc(MatricesBlacsContext::instance());
    const dist_matrix::BlacsContext& bc = *mbc.bcxt();
    const int nst                       = omatrix.m();

    // get z=o*o^t
    dist_matrix::DistMatrix<DataType> zmat("z", bc, nst, nst);
    zmat.gemm('n', 't', 1., omatrix, omatrix, 0.);

    dist_matrix::DistMatrix<DataType> vmat("v", bc, nst, nst);
    std::vector<DataType> eigenvalues(nst);

    zmat.syev('V', 'u', eigenvalues, vmat);

    for (int i = 0; i < nst; i++)
        eigenvalues[i] = 1. / sqrt(eigenvalues[i]);

    dist_matrix::DistMatrix<DataType> gamma(
        "Gamma", bc, &eigenvalues[0], nst, nst);

    dist_matrix::DistMatrix<DataType> work("w", bc, nst, nst);
    // work = vmat*gamma with gamma symmetric
    work.symm('r', 'l', 1., gamma, vmat, 0.);

    // zmat = work * vmat^T
    zmat.gemm('n', 't', 1., work, vmat, 0.);

    rotation.gemm('n', 'n', 1., zmat, omatrix, 0.);
}

// rotate symmetric matrix mat
template <typename DataType>
void rotateSym(dist_matrix::DistMatrix<DataType>& mat,
    const dist_matrix::DistMatrix<DataType>& rotation_matrix,
    dist_matrix::DistMatrix<DataType>& work)
{
    work.symm('l', 'l', 1., mat, rotation_matrix, 0.);
    mat.gemm('t', 'n', 1., rotation_matrix, work, 0.);
}

template <typename DataType>
void sqrtDistMatrix(dist_matrix::DistMatrix<DataType>& u)
{
    // std::cout << "sqrtDistMatrix()" << std::endl;
    const int nst = u.m();

    dist_matrix::DistMatrix<DataType> w("w", nst, nst);
    dist_matrix::DistMatrix<DataType> z("z", nst, nst);

    std::vector<DataType> eigenvalues(nst);

    // a = (u+Id).
    dist_matrix::DistMatrix<DataType> a(u);
    w.identity();
    a.axpy(1., w);

    // w = ( (2*Id + u**T + u) )**(-1/2)
    w.transpose(1., u, 2.);
    w.axpy(1., u);
    w.syev('v', 'l', eigenvalues, z);
    for (int i = 0; i < nst; i++)
    {
        eigenvalues[i] = 1. / sqrt(eigenvalues[i]);
    }
    dist_matrix::DistMatrix<DataType> g("g", &eigenvalues[0], nst);

    // u = z * g * z**T
    w.symm('r', 'l', 1., g, z, 0.);
    g.gemm('n', 't', 1., w, z, 0.);

    // u = a * g
    u.symm('r', 'l', 1., g, a, 0.);
}

template void getProcrustesTransform(dist_matrix::DistMatrix<double>& q);
template void getAlignFrobeniusTransform(
    dist_matrix::DistMatrix<double>& omatrix,
    dist_matrix::DistMatrix<double>& rotation);
template void rotateSym(dist_matrix::DistMatrix<double>& mat,
    const dist_matrix::DistMatrix<double>& rotation_matrix,
    dist_matrix::DistMatrix<double>& work);
template void sqrtDistMatrix(dist_matrix::DistMatrix<double>&);
