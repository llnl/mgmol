// Copyright (c) 2017, Lawrence Livermore National Security, LLC and
// UT-Battelle, LLC.
// Produced at the Lawrence Livermore National Laboratory and the Oak Ridge
// National Laboratory.
// LLNL-CODE-743438
// All rights reserved.
// This file is part of MGmol. For details, see https://github.com/llnl/mgmol.
// Please also read this link https://github.com/llnl/mgmol/LICENSE

#include "mgmol_mpi_tools.h"

#include <cassert>
#include <cstring>
#include <iostream>
#include <memory>

namespace mgmol_tools
{
namespace
{
    int reduceInPlace(
        int* buf, int count, MPI_Op op, const int root, const MPI_Comm comm)
    {
        int mype = 0;
        assert(comm != MPI_COMM_NULL);
        MPI_Comm_rank(comm, &mype);

        std::unique_ptr<int[]> recvbuf(new int[count]);
        int ret = reduce(buf, recvbuf.get(), count, op, root, comm);

        // recvbuf is not valid if the reduction failed
        if (ret == MPI_SUCCESS && mype == root)
            memcpy(buf, recvbuf.get(), count * sizeof(int));

        return ret;
    }
}

namespace
{
    // MPI datatype of the scalar types handled by gatherVImpl()
    template <class T>
    struct MPIDatatype;

    template <>
    struct MPIDatatype<int>
    {
        static MPI_Datatype get() { return MPI_INT; }
    };

    template <>
    struct MPIDatatype<short>
    {
        static MPI_Datatype get() { return MPI_SHORT; }
    };

    template <>
    struct MPIDatatype<unsigned short>
    {
        static MPI_Datatype get() { return MPI_UNSIGNED_SHORT; }
    };

    template <>
    struct MPIDatatype<double>
    {
        static MPI_Datatype get() { return MPI_DOUBLE; }
    };

    template <>
    struct MPIDatatype<float>
    {
        static MPI_Datatype get() { return MPI_FLOAT; }
    };

    template <class T>
    int reduceImpl(T* sendbuf, T* recvbuf, int count, MPI_Op op, const int root,
        const MPI_Comm comm)
    {
        assert(comm != MPI_COMM_NULL);
        int mpi_err = MPI_Reduce(
            sendbuf, recvbuf, count, MPIDatatype<T>::get(), op, root, comm);
        if (mpi_err != MPI_SUCCESS)
        {
            std::cerr << "ERROR in MPI_Reduce of size " << count << "!!!"
                      << std::endl;
        }
        return mpi_err;
    }

    // recvbuf is only modified on the root task. If MPI_Gather fails, the
    // counts and displacements are not valid and recvbuf is not modified; if
    // MPI_Gatherv fails, recvbuf has been resized and its content is
    // unspecified.
    template <class T>
    int gatherVImpl(std::vector<T>& sendbuf, std::vector<T>& recvbuf,
        const int root, const MPI_Comm comm)
    {
        int mype = 0;
        int size = 1;
        MPI_Comm_rank(comm, &mype);
        MPI_Comm_size(comm, &size);

        // number of elements sent by each task (valid on the root task only)
        const int sendcount = (int)sendbuf.size();
        std::vector<int> recvcounts(size);
        int mpi_err = MPI_Gather(
            &sendcount, 1, MPI_INT, recvcounts.data(), 1, MPI_INT, root, comm);
        if (mpi_err != MPI_SUCCESS)
        {
            std::cerr << "ERROR in MPI_Gather in mgmol_tools::gatherV() !!!"
                      << std::endl;
            return mpi_err;
        }

        std::vector<int> displs(size);
        if (mype == root)
        {
            displs[0] = 0;
            for (int i = 1; i < size; i++)
                displs[i] = displs[i - 1] + recvcounts[i - 1];

            recvbuf.resize(displs[size - 1] + recvcounts[size - 1]);
        }
        mpi_err = MPI_Gatherv(sendbuf.data(), sendcount, MPIDatatype<T>::get(),
            recvbuf.data(), recvcounts.data(), displs.data(),
            MPIDatatype<T>::get(), root, comm);
        if (mpi_err != MPI_SUCCESS)
            std::cerr << "ERROR in MPI_Gatherv in mgmol_tools::gatherV() !!!"
                      << std::endl;

        return mpi_err;
    }
} // namespace

int reduce(short* sendbuf, short* recvbuf, int count, MPI_Op op, const int root,
    const MPI_Comm comm)
{
    return reduceImpl(sendbuf, recvbuf, count, op, root, comm);
}

int reduce(int* sendbuf, int* recvbuf, int count, MPI_Op op, const int root,
    const MPI_Comm comm)
{
    return reduceImpl(sendbuf, recvbuf, count, op, root, comm);
}

int reduce(double* sendbuf, double* recvbuf, int count, MPI_Op op,
    const int root, const MPI_Comm comm)
{
    return reduceImpl(sendbuf, recvbuf, count, op, root, comm);
}

int reduce(float* sendbuf, float* recvbuf, int count, MPI_Op op, const int root,
    const MPI_Comm comm)
{
    return reduceImpl(sendbuf, recvbuf, count, op, root, comm);
}

int gatherV(std::vector<std::string>& sendbuf,
    std::vector<std::string>& recvbuf, const int root, const MPI_Comm comm)
{
    int mype = 0;
    int size = 1;
    assert(comm != MPI_COMM_NULL);
    MPI_Comm_rank(comm, &mype);
    MPI_Comm_size(comm, &size);

    int vcount  = (int)sendbuf.size();
    int mpi_err = reduceInPlace(&vcount, 1, MPI_SUM, root, comm);
    if (mpi_err != MPI_SUCCESS) return mpi_err;

    int sendcount;
    int totchars = 0;
    // first get length of each string
    std::vector<int> locstrlen;
    std::vector<int> strLen(vcount, 0);
    sendcount = 0;
    for (std::vector<std::string>::iterator str = sendbuf.begin();
         str != sendbuf.end(); ++str)
    {
        std::string s = *str;
        sendcount += s.length();
        locstrlen.push_back(s.length());
    }
    mpi_err = gatherV(locstrlen, strLen, root, comm);
    if (mpi_err != MPI_SUCCESS) return mpi_err;

    // convert string to char array
    std::unique_ptr<char[]> charStr(new char[sendcount]);
    int idx = 0;
    for (std::vector<std::string>::iterator str = sendbuf.begin();
         str != sendbuf.end(); ++str)
    {
        std::string s = *str;
        memcpy(&charStr[idx], s.c_str(), s.size());
        idx += s.size();
    }
    assert(idx == sendcount);

    std::vector<int> recvcounts(size);
    mpi_err = MPI_Gather(
        &sendcount, 1, MPI_INT, recvcounts.data(), 1, MPI_INT, root, comm);
    if (mpi_err != MPI_SUCCESS)
    {
        std::cerr << "ERROR in MPI_Gather in mgmol_tools::gatherV() !!!"
                  << std::endl;
        return mpi_err;
    }

    std::vector<int> displs(size);
    if (mype == root)
    {
        displs[0] = 0;
        totchars  = recvcounts[size - 1];
        for (int i = 1; i < size; i++)
        {
            displs[i] = displs[i - 1] + recvcounts[i - 1];
            totchars += recvcounts[i - 1];
        }
    }
    std::unique_ptr<char[]> recvdata(new char[totchars]);
    mpi_err = MPI_Gatherv(&charStr[0], sendcount, MPI_CHAR, &recvdata[0],
        recvcounts.data(), displs.data(), MPI_CHAR, root, comm);
    if (mpi_err != MPI_SUCCESS)
    {
        std::cerr << "ERROR in MPI_Gatherv in mgmol_tools::gatherV() !!!"
                  << std::endl;
        return mpi_err;
    }

    // reset recvbuf
    recvbuf.clear();
    if (mype == root)
    {
        int pos = 0;
        for (int i = 0; i < vcount; i++)
        {
            std::unique_ptr<char[]> str(new char[strLen[i] + 1]);
            str[strLen[i]] = '\0';
            memcpy(str.get(), &recvdata[pos], strLen[i] * sizeof(char));
            std::string cstr;
            cstr.assign(str.get());
            recvbuf.push_back(cstr);
            pos += strLen[i] * sizeof(char);
        }
    }

    return mpi_err;
}

int gatherV(std::vector<int>& sendbuf, std::vector<int>& recvbuf,
    const int root, const MPI_Comm comm)
{
    return gatherVImpl(sendbuf, recvbuf, root, comm);
}

int gatherV(std::vector<unsigned short>& sendbuf,
    std::vector<unsigned short>& recvbuf, const int root, const MPI_Comm comm)
{
    return gatherVImpl(sendbuf, recvbuf, root, comm);
}

int gatherV(std::vector<double>& sendbuf, std::vector<double>& recvbuf,
    const int root, const MPI_Comm comm)
{
    return gatherVImpl(sendbuf, recvbuf, root, comm);
}

int gatherV(std::vector<float>& sendbuf, std::vector<float>& recvbuf,
    const int root, const MPI_Comm comm)
{
    return gatherVImpl(sendbuf, recvbuf, root, comm);
}

int allreduce(
    short* sendbuf, short* recvbuf, int count, MPI_Op op, const MPI_Comm comm)
{
    int mpi_err = MPI_Allreduce(sendbuf, recvbuf, count, MPI_SHORT, op, comm);
    if (mpi_err != MPI_SUCCESS)
    {
        std::cerr << "ERROR in MPI_Allreduce(int*, int*) of size " << count
                  << "!!!" << std::endl;
    }
    return mpi_err;
}
}
