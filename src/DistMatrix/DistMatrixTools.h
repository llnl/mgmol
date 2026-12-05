// Copyright (c) 2017, Lawrence Livermore National Security, LLC and
// UT-Battelle, LLC.
// Produced at the Lawrence Livermore National Laboratory and the Oak Ridge
// National Laboratory.
// LLNL-CODE-743438
// All rights reserved.
// This file is part of MGmol. For details, see https://github.com/llnl/mgmol.
// Please also read this link https://github.com/llnl/mgmol/LICENSE

#include "DistMatrix.h"

template <typename DataType>
void getProcrustesTransform(dist_matrix::DistMatrix<DataType>& q);
template <typename DataType>
void getAlignFrobeniusTransform(dist_matrix::DistMatrix<DataType>& omatrix,
    dist_matrix::DistMatrix<DataType>& rotation);
template <typename DataType>
void rotateSym(dist_matrix::DistMatrix<DataType>& mat,
    const dist_matrix::DistMatrix<DataType>& rotation_matrix,
    dist_matrix::DistMatrix<DataType>& work);
template <typename DataType>
void sqrtDistMatrix(dist_matrix::DistMatrix<DataType>& u);
