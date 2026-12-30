// Copyright (c) 2017, Lawrence Livermore National Security, LLC and
// UT-Battelle, LLC.
// Produced at the Lawrence Livermore National Laboratory and the Oak Ridge
// National Laboratory.
// LLNL-CODE-743438
// All rights reserved.
// This file is part of MGmol. For details, see https://github.com/llnl/mgmol.
// Please also read this link https://github.com/llnl/mgmol/LICENSE

#include "MGmol_MPI.h"
#include "Timer.h"
#include "mgmol_mpi_tools.h"

#include <cstring>
#include <iostream>
#include <memory>

#define MIN(a, b) (((a) < (b)) ? (a) : (b))
#define MAX_SIZE (262144)

Timer MGmol_MPI::split_allreduce_sums_tm_("split_allreduce_sums");

MGmol_MPI* MGmol_MPI::pinstance_ = nullptr;
std::ostream* MGmol_MPI::os_     = nullptr;

MPI_Comm MGmol_MPI::comm_global_         = MPI_COMM_NULL;
MPI_Comm MGmol_MPI::comm_spin_           = MPI_COMM_NULL;
MPI_Comm MGmol_MPI::comm_different_spin_ = MPI_COMM_NULL;
MPI_Comm MGmol_MPI::comm_images_         = MPI_COMM_NULL;

int MGmol_MPI::mype_      = -1;
int MGmol_MPI::mype_spin_ = -1;
int MGmol_MPI::size_      = -1;

short MGmol_MPI::myspin_ = -1;
short MGmol_MPI::nspin_  = -1;

short MGmol_MPI::myimage_ = -1;
short MGmol_MPI::nimages_ = -1;

MGmol_MPI::MGmol_MPI()
{
    assert(comm_spin_ != MPI_COMM_NULL);

    MPI_Comm_size(comm_spin_, &size_);
    MPI_Comm_rank(comm_spin_, &mype_spin_);
    if (mype_spin_ == 0)
        *os_ << "MGmol instance using " << size_ << " MPI tasks" << std::endl;
}

void MGmol_MPI::printTimers(std::ostream& os)
{
    split_allreduce_sums_tm_.print(os);
}

void MGmol_MPI::setupComm(
    const MPI_Comm comm, const bool with_spin, const int nimages)
{
    assert(pinstance_ == nullptr);

    comm_global_ = comm;

    int npes;
    MPI_Comm_rank(comm, &mype_);
    MPI_Comm_size(comm, &npes);

    nimages_ = nimages;

    if (nimages_ > 1)
    {
        // cout<<"nimages="<<nimages_<<endl;
        // create communicator to communicate data within one image calculation
        int npes_sub = npes / nimages_;
        assert(nimages_ * npes_sub == npes);
        myimage_ = mype_ / npes_sub; // 0 to nimages_-1
        assert(myimage_ >= 0 && myimage_ < nimages_);
        int key = mype_ % npes_sub;
#ifndef NDEBUG
        int mpirc =
#endif
            MPI_Comm_split(comm, myimage_, key, &comm_spin_);
        // cout<<"myimage_="<<myimage_<<", key="<<key<<", comm_="<<comm_<<endl;
        assert(mpirc == MPI_SUCCESS);

        // create communicator to communicate data from other images
        int color = mype_ % npes_sub;
#ifndef NDEBUG
        mpirc =
#endif
            MPI_Comm_split(comm, color, myimage_, &comm_images_);
        assert(mpirc == MPI_SUCCESS);

        MPI_Comm_size(comm_images_, &npes);
        assert(npes == nimages_);

        nspin_  = 1;
        myspin_ = 0;
    }
    else
    {
        if (with_spin)
        {
            if (npes % 2 != 0 && mype_ == 0)
            {
                std::cerr
                    << " Calculation with spin requires even number of MPI "
                       "tasks!!!"
                    << std::endl;
                MPI_Abort(comm, EXIT_FAILURE);
            }

            // create communicator to communicate data within one spin
            // calculation
            int npes_sub = npes / 2;
            int color    = mype_ / npes_sub; // 0 or 1
            assert(color == 0 || color == 1);
            int key = mype_ % npes_sub;
            assert(key < npes_sub);
            int mpierr = MPI_Comm_split(comm_global_, color, key, &comm_spin_);
            if (mpierr != MPI_SUCCESS)
            {
                std::cerr << " Error in creating spin subcommunicator!!!"
                          << std::endl;
                MPI_Abort(comm, EXIT_FAILURE);
            }

            MPI_Barrier(comm_global_);

            // create communicator to communicate data from other spin
            color = mype_ % npes_sub;
            key   = mype_ / npes_sub; // 0 or 1
            assert(key == 0 || key == 1);
            assert(color < npes_sub);
            mpierr = MPI_Comm_split(
                comm_global_, color, key, &comm_different_spin_);
            if (mpierr != MPI_SUCCESS)
            {
                std::cerr << " Error in creating across spin subcommunicator!!!"
                          << std::endl;
                MPI_Abort(comm, EXIT_FAILURE);
            }
            nspin_  = 2;
            myspin_ = key;

            MPI_Comm_size(comm_different_spin_, &npes);
            assert(npes == 2);
        }
        else
        {
            comm_spin_ = comm_global_;
            nspin_     = 1;
            myspin_    = 0;
        }
    }
    MPI_Comm_rank(comm_spin_, &mype_spin_);
}

// namespace without a name restricts visibility of everything declared inside
// it to the current file
namespace
{
// MPI datatype, and name used in the error messages, of the scalar types that
// can be communicated
template <class T>
struct MPITraits;

template <>
struct MPITraits<double>
{
    static MPI_Datatype type() { return MPI_DOUBLE; }
    static const char* name() { return "double"; }
};

template <>
struct MPITraits<float>
{
    static MPI_Datatype type() { return MPI_FLOAT; }
    static const char* name() { return "float"; }
};

template <>
struct MPITraits<int>
{
    static MPI_Datatype type() { return MPI_INT; }
    static const char* name() { return "int"; }
};

template <>
struct MPITraits<short>
{
    static MPI_Datatype type() { return MPI_SHORT; }
    static const char* name() { return "short"; }
};

template <>
struct MPITraits<unsigned short>
{
    static MPI_Datatype type() { return MPI_UNSIGNED_SHORT; }
    static const char* name() { return "unsigned short"; }
};

template <>
struct MPITraits<char>
{
    static MPI_Datatype type() { return MPI_CHAR; }
    static const char* name() { return "char"; }
};
} // namespace

// The functions below implement the communication functions of the class for
// all the scalar types. They are members (and not free functions) because
// MGMOL_MPI_ERROR calls MGmol_MPI::abort().

template <class T>
int MGmol_MPI::bcastImpl(T* val, int size, int root, MPI_Comm comm) const
{
    int mpi_err = MPI_Bcast(val, size, MPITraits<T>::type(), root, comm);
    if (mpi_err != MPI_SUCCESS)
    {
        MGMOL_MPI_ERROR("MPI_Bcast(" << MPITraits<T>::name()
                                     << "*, int) of size " << size << "!!!");
    }
    return mpi_err;
}

template <class T>
int MGmol_MPI::allreduceImpl(
    T* sendbuf, T* recvbuf, int count, MPI_Op op, MPI_Comm comm) const
{
    int mpi_err = MPI_Allreduce(
        sendbuf, recvbuf, count, MPITraits<T>::type(), op, comm);
    if (mpi_err != MPI_SUCCESS)
    {
        MGMOL_MPI_ERROR("MPI_Allreduce(" << MPITraits<T>::name() << "*, "
                                         << MPITraits<T>::name()
                                         << "*) of size " << count << "!!!");
    }
    return mpi_err;
}

template <class T>
int MGmol_MPI::allreduceInPlaceImpl(
    T* buf, int count, MPI_Op op, MPI_Comm comm) const
{
    std::unique_ptr<T[]> recvbuf(new T[count]);
    int ret = allreduceImpl(buf, recvbuf.get(), count, op, comm);

    memcpy(buf, recvbuf.get(), count * sizeof(T));

    return ret;
}

template <class T>
int MGmol_MPI::reduceInPlaceImpl(
    T* buf, int count, MPI_Op op, const int root) const
{
    std::unique_ptr<T[]> recvbuf(new T[count]);
    int ret = reduce(buf, recvbuf.get(), count, op, root);

    if (mype_spin_ == root) memcpy(buf, recvbuf.get(), count * sizeof(T));

    return ret;
}

template <class T>
int MGmol_MPI::allreduceSpinImpl(
    T* sendbuf, T* recvbuf, int count, MPI_Op op) const
{
    if (nspin_ == 1) return 0;

    assert(comm_different_spin_ != MPI_COMM_NULL);
    return allreduceImpl(sendbuf, recvbuf, count, op, comm_different_spin_);
}

template <class T>
int MGmol_MPI::exchangeDataSpinImpl(
    T* localdata, T* remotedata, int count) const
{
    if (nspin_ == 1) return 0;

    assert(localdata != nullptr);
    assert(remotedata != nullptr);
    assert(myspin_ == 0 || myspin_ == 1);

    assert(comm_different_spin_ != MPI_COMM_NULL);
    MPI_Request requestr;
    int src = (myspin_ + 1) % 2;
    int dst = src;
    assert(dst == 0 || dst == 1);
    int mpi_err = MPI_Irecv(remotedata, count, MPITraits<T>::type(), src,
        myspin_, comm_different_spin_, &requestr);
    if (mpi_err != MPI_SUCCESS)
    {
        MGMOL_MPI_ERROR("MGmol_MPI::exchangeDataSpin(), MPI_Irecv failed!!!");
    }
    MPI_Request requests;
    mpi_err = MPI_Isend(localdata, count, MPITraits<T>::type(), dst,
        (myspin_ + 1) % 2, comm_different_spin_, &requests);
    if (mpi_err != MPI_SUCCESS)
    {
        MGMOL_MPI_ERROR("MGmol_MPI::exchangeDataSpin(), MPI_Isend failed!!!");
    }

    mpi_err = MPI_Wait(&requestr, MPI_STATUS_IGNORE);
    if (mpi_err != MPI_SUCCESS)
    {
        MGMOL_MPI_ERROR("MGmol_MPI::exchangeDataSpin() !!!");
    }

    return mpi_err;
}

template <class T>
int MGmol_MPI::sendImpl(T* sendbuf, int count, int dest) const
{
    int mpi_err
        = MPI_Send(sendbuf, count, MPITraits<T>::type(), dest, 0, comm_spin_);
    if (mpi_err != MPI_SUCCESS)
    {
        MGMOL_MPI_ERROR("MPI_Send() of size " << count << "!!!");
    }
    return mpi_err;
}

template <class T>
int MGmol_MPI::recvImpl(T* recvbuf, int count, int src) const
{
    MPI_Status status;
    int mpi_err = MPI_Recv(
        recvbuf, count, MPITraits<T>::type(), src, 0, comm_spin_, &status);
    if (mpi_err != MPI_SUCCESS)
    {
        MGMOL_MPI_ERROR("MPI_Recv() of size " << count << "!!!");
    }
    return mpi_err;
}

template <class T>
int MGmol_MPI::gatherImpl(
    T* sendbuf, int count, T* recvbuf, int recvbufsize, int root)
{
    if (count * size_ != recvbufsize) MGMOL_MPI_ERROR("incorrect array sizes!");

    int mpi_err = MPI_Gather(sendbuf, count, MPITraits<T>::type(), recvbuf,
        count, MPITraits<T>::type(), root, comm_spin_);
    if (mpi_err != MPI_SUCCESS)
    {
        MGMOL_MPI_ERROR("MPI_Gather for " << MPITraits<T>::name()
                                          << " in MGmol_MPI::gather() !!!");
    }
    return mpi_err;
}

template <class T>
int MGmol_MPI::allGatherImpl(T* sendbuf, int count, T* recvbuf, int recvbufsize)
{
    if (count * size_ != recvbufsize) MGMOL_MPI_ERROR("incorrect array sizes!");

    int mpi_err = MPI_Allgather(sendbuf, count, MPITraits<T>::type(), recvbuf,
        count, MPITraits<T>::type(), comm_spin_);
    if (mpi_err != MPI_SUCCESS)
    {
        MGMOL_MPI_ERROR("MPI_Allgather for "
                        << MPITraits<T>::name()
                        << " in MGmol_MPI::allGather() !!!");
    }
    return mpi_err;
}

template <class T>
int MGmol_MPI::allGatherVectorImpl(
    std::vector<T>& sendbuf, std::vector<T>& recvbuf)
{
    if (sendbuf.size() * size_ != recvbuf.size())
        MGMOL_MPI_ERROR("incorrect array sizes!");

    return allGatherImpl(sendbuf.data(), (int)sendbuf.size(), recvbuf.data(),
        (int)recvbuf.size());
}

template <class T>
int MGmol_MPI::allGatherImagesImpl(
    std::vector<T>& sendbuf, std::vector<T>& recvbuf)
{
    assert(comm_images_ != MPI_COMM_NULL);
    if (sendbuf.size() * nimages_ != recvbuf.size())
    {
        std::cerr << "sendbuf.size()=" << sendbuf.size()
                  << ", recvbuf.size()=" << recvbuf.size()
                  << ", nimages_=" << nimages_ << std::endl;
        MGMOL_MPI_ERROR("incorrect array sizes for "
                        << MPITraits<T>::name()
                        << " in MGmol_MPI::allGatherImagesImpl() !!!");
    }
    assert(sendbuf.size() * nimages_ == recvbuf.size());
    int count   = (int)sendbuf.size();
    int mpi_err = MPI_Allgather(sendbuf.data(), count, MPITraits<T>::type(),
        recvbuf.data(), count, MPITraits<T>::type(), comm_images_);
    if (mpi_err != MPI_SUCCESS)
    {
        MGMOL_MPI_ERROR("MPI_Allgather for "
                        << MPITraits<T>::name()
                        << " in MGmol_MPI::allGatherImages() !!!");
    }
    return mpi_err;
}

template <class T>
int MGmol_MPI::allGatherVImpl(std::vector<T>& sendbuf, std::vector<T>& recvbuf)
{
    int sendcount = (int)sendbuf.size();
    std::vector<int> recvcounts(size_);
    int mpi_err = MPI_Allgather(
        &sendcount, 1, MPI_INT, recvcounts.data(), 1, MPI_INT, comm_spin_);
    if (mpi_err != MPI_SUCCESS)
    {
        MGMOL_MPI_ERROR("MPI_Allgather in MGmol_MPI::allGatherV() !!!");
    }

    std::vector<int> displs(size_);
    displs[0] = 0;
    for (int i = 1; i < size_; i++)
    {
        displs[i] = displs[i - 1] + recvcounts[i - 1];
    }

    recvbuf.resize(displs[size_ - 1] + recvcounts[size_ - 1]);

    mpi_err = MPI_Allgatherv(sendbuf.data(), sendcount, MPITraits<T>::type(),
        recvbuf.data(), recvcounts.data(), displs.data(), MPITraits<T>::type(),
        comm_spin_);
    if (mpi_err != MPI_SUCCESS)
    {
        MGMOL_MPI_ERROR("MPI_Allgatherv in MGmol_MPI::allGatherV() !!!");
    }
    return mpi_err;
}

template <class T>
int MGmol_MPI::scatterImpl(
    T* sendbuf, int sendbufsize, T* recvbuf, int count, int root)
{
    if (count * size_ != sendbufsize)
        MGMOL_MPI_ERROR("incorrect scatter size!!!");

    int mpi_err = MPI_Scatter(sendbuf, count, MPITraits<T>::type(), recvbuf,
        count, MPITraits<T>::type(), root, comm_spin_);
    if (mpi_err != MPI_SUCCESS)
    {
        MGMOL_MPI_ERROR("MPI_Scatter for " << MPITraits<T>::name()
                                           << " in MGmol_MPI::scatter() !!!");
    }
    return mpi_err;
}

template <class T>
void MGmol_MPI::splitAllreduceSumsImpl(T* array, const int nelements)
{
    if (nelements <= 0) return;

    split_allreduce_sums_tm_.start();

    const int work_size = MIN(MAX_SIZE, nelements);
    std::unique_ptr<T[]> work(new T[work_size]);

    const int nblocks   = nelements / work_size;
    const int remainder = nelements % work_size;

    T* array_ptr = array;

    for (int block = 0; block < nblocks; block++)
    {
        int rc = MPI_Allreduce(array_ptr, work.get(), work_size,
            MPITraits<T>::type(), MPI_SUM, commSpin());
        if (rc != MPI_SUCCESS)
        {
            MGMOL_MPI_ERROR(
                "MPI_allreduce " << MPITraits<T>::name() << " sum failed!!!");
        }
        memcpy(array_ptr, work.get(), work_size * sizeof(T));

        array_ptr += work_size;
    }

    if (remainder)
    {
        int rc = MPI_Allreduce(array_ptr, work.get(), remainder,
            MPITraits<T>::type(), MPI_SUM, commSpin());
        if (rc != MPI_SUCCESS)
        {
            MGMOL_MPI_ERROR(
                "MPI_allreduce " << MPITraits<T>::name() << " sum failed!!!");
        }
        memcpy(array_ptr, work.get(), remainder * sizeof(T));
    }

    split_allreduce_sums_tm_.stop();
}

int MGmol_MPI::bcast(double* val, int size, int root) const
{
    return bcastImpl(val, size, root, comm_spin_);
}

int MGmol_MPI::bcast(float* val, int size, int root) const
{
    return bcastImpl(val, size, root, comm_spin_);
}

int MGmol_MPI::bcast(int* val, int size, int root) const
{
    return bcastImpl(val, size, root, comm_spin_);
}

int MGmol_MPI::bcast(short* val, int size, int root) const
{
    return bcastImpl(val, size, root, comm_spin_);
}

int MGmol_MPI::bcast(char* val, int size, int root) const
{
    return bcastImpl(val, size, root, comm_spin_);
}

int MGmol_MPI::bcastGlobal(double* val, int size, int root) const
{
    return bcastImpl(val, size, root, comm_global_);
}

int MGmol_MPI::bcastGlobal(short* val, int size, int root) const
{
    return bcastImpl(val, size, root, comm_global_);
}

int MGmol_MPI::bcastGlobal(int* val, int size, int root) const
{
    return bcastImpl(val, size, root, comm_global_);
}

int MGmol_MPI::reduce(double* sendbuf, double* recvbuf, int count, MPI_Op op,
    const int root) const
{
    return mgmol_tools::reduce(sendbuf, recvbuf, count, op, root, comm_spin_);
}
int MGmol_MPI::reduce(
    float* sendbuf, float* recvbuf, int count, MPI_Op op, const int root) const
{
    return mgmol_tools::reduce(sendbuf, recvbuf, count, op, root, comm_spin_);
}
int MGmol_MPI::reduce(
    int* sendbuf, int* recvbuf, int count, MPI_Op op, const int root) const
{
    return mgmol_tools::reduce(sendbuf, recvbuf, count, op, root, comm_spin_);
}
int MGmol_MPI::reduce(
    short* sendbuf, short* recvbuf, int count, MPI_Op op, const int root) const
{
    return mgmol_tools::reduce(sendbuf, recvbuf, count, op, root, comm_spin_);
}
int MGmol_MPI::allreduce(
    double* sendbuf, double* recvbuf, int count, MPI_Op op) const
{
    return allreduceImpl(sendbuf, recvbuf, count, op, comm_spin_);
}

int MGmol_MPI::allreduce(
    float* sendbuf, float* recvbuf, int count, MPI_Op op) const
{
    return allreduceImpl(sendbuf, recvbuf, count, op, comm_spin_);
}

int MGmol_MPI::allreduce(int* sendbuf, int* recvbuf, int count, MPI_Op op) const
{
    return allreduceImpl(sendbuf, recvbuf, count, op, comm_spin_);
}

int MGmol_MPI::allreduce(
    short* sendbuf, short* recvbuf, int count, MPI_Op op) const
{
    return allreduceImpl(sendbuf, recvbuf, count, op, comm_spin_);
}

int MGmol_MPI::allreduceGlobal(
    int* sendbuf, int* recvbuf, int count, MPI_Op op) const
{
    return allreduceImpl(sendbuf, recvbuf, count, op, comm_global_);
}

int MGmol_MPI::allreduceGlobal(
    double* sendbuf, double* recvbuf, int count, MPI_Op op) const
{
    return allreduceImpl(sendbuf, recvbuf, count, op, comm_global_);
}

int MGmol_MPI::allreduceImages(
    double* sendbuf, double* recvbuf, int count, MPI_Op op) const
{
    return allreduceImpl(sendbuf, recvbuf, count, op, comm_images_);
}

int MGmol_MPI::getRankMinVal(const double val, int* rank)
{
    typedef struct
    {
        double val;
        int rank;
    } VALRANK;

    VALRANK in;
    VALRANK out;
    in.val  = val;
    in.rank = mype_spin_;

    MPI_Reduce(&in, &out, 1, MPI_DOUBLE_INT, MPI_MINLOC, 0, comm_spin_);

    *rank       = out.rank;
    int mpi_err = MPI_Bcast(rank, 1, MPI_INT, 0, comm_spin_);

    return mpi_err;
}

int MGmol_MPI::getRankMaxVal(const float val, int* rank)
{
    typedef struct
    {
        float val;
        int rank;
    } VALRANK;

    VALRANK in;
    VALRANK out;
    in.val  = val;
    in.rank = mype_spin_;

    MPI_Reduce(&in, &out, 1, MPI_FLOAT_INT, MPI_MAXLOC, 0, comm_spin_);

    *rank       = out.rank;
    int mpi_err = MPI_Bcast(rank, 1, MPI_INT, 0, comm_spin_);

    return mpi_err;
}

int MGmol_MPI::reduce(double* buf, int count, MPI_Op op, const int root) const
{
    return reduceInPlaceImpl(buf, count, op, root);
}

int MGmol_MPI::reduce(float* buf, int count, MPI_Op op, const int root) const
{
    return reduceInPlaceImpl(buf, count, op, root);
}

int MGmol_MPI::reduce(int* buf, int count, MPI_Op op, const int root) const
{
    return reduceInPlaceImpl(buf, count, op, root);
}

int MGmol_MPI::reduce(short* buf, int count, MPI_Op op, const int root) const
{
    return reduceInPlaceImpl(buf, count, op, root);
}

int MGmol_MPI::allreduce(double* buf, int count, MPI_Op op) const
{
    return allreduceInPlaceImpl(buf, count, op, comm_spin_);
}

int MGmol_MPI::allreduce(float* buf, int count, MPI_Op op) const
{
    return allreduceInPlaceImpl(buf, count, op, comm_spin_);
}

int MGmol_MPI::allreduce(int* buf, int count, MPI_Op op) const
{
    return allreduceInPlaceImpl(buf, count, op, comm_spin_);
}

int MGmol_MPI::allreduceGlobal(int* buf, int count, MPI_Op op) const
{
    return allreduceInPlaceImpl(buf, count, op, comm_global_);
}

int MGmol_MPI::allreduceGlobal(double* buf, int count, MPI_Op op) const
{
    return allreduceInPlaceImpl(buf, count, op, comm_global_);
}

int MGmol_MPI::allreduce(short* buf, int count, MPI_Op op) const
{
    return allreduceInPlaceImpl(buf, count, op, comm_spin_);
}

int MGmol_MPI::allreduceImages(double* buf, int count, MPI_Op op) const
{
    return allreduceInPlaceImpl(buf, count, op, comm_images_);
}

int MGmol_MPI::allreduceSpin(
    double* sendbuf, double* recvbuf, int count, MPI_Op op) const
{
    return allreduceSpinImpl(sendbuf, recvbuf, count, op);
}

int MGmol_MPI::allreduceSpin(
    float* sendbuf, float* recvbuf, int count, MPI_Op op) const
{
    return allreduceSpinImpl(sendbuf, recvbuf, count, op);
}

int MGmol_MPI::exchangeDataSpin(
    double* localdata, double* remotedata, int count) const
{
    return exchangeDataSpinImpl(localdata, remotedata, count);
}

int MGmol_MPI::exchangeDataSpin(
    float* localdata, float* remotedata, int count) const
{
    return exchangeDataSpinImpl(localdata, remotedata, count);
}

bool MGmol_MPI::compareSpin(const double val)
{
    double otherval;
    double myval = val;
    exchangeDataSpin(&myval, &otherval, 1);
    if (std::abs(val - otherval) > 1.e-8)
    {
        if (instancePE0())
        {
            MGMOL_MPI_ERROR("val=" << val << ", other val=" << otherval);
        }
    }
    return true;
}

int MGmol_MPI::send(double* sendbuf, int count, int dest) const
{
    return sendImpl(sendbuf, count, dest);
}

int MGmol_MPI::recv(double* recvbuf, int count, int src) const
{
    return recvImpl(recvbuf, count, src);
}

int MGmol_MPI::send(float* sendbuf, int count, int dest) const
{
    return sendImpl(sendbuf, count, dest);
}

int MGmol_MPI::recv(float* recvbuf, int count, int src) const
{
    return recvImpl(recvbuf, count, src);
}

int MGmol_MPI::send(int* sendbuf, int count, int dest) const
{
    return sendImpl(sendbuf, count, dest);
}

int MGmol_MPI::recv(int* recvbuf, int count, int src) const
{
    return recvImpl(recvbuf, count, src);
}

int MGmol_MPI::bcast(std::string& common_string) const
{
    return bcast(common_string, comm_spin_);
}

int MGmol_MPI::bcastGlobal(std::string& common_string) const
{
    return bcast(common_string, comm_global_);
}

int MGmol_MPI::bcast(std::string& common_string, MPI_Comm comm) const
{
    short size_str = (short)common_string.size();
    int mpi_err    = MPI_Bcast(&size_str, 1, MPI_SHORT, 0, comm);
    if (mpi_err != MPI_SUCCESS)
    {
        MGMOL_MPI_ERROR("MGmol_MPI::bcast(), ERROR in bcast of 1 short!!!");
    }
    assert(size_str < 256);

    std::vector<char> buffer_vec(size_str + 1);
    char* buffer = buffer_vec.data();
    if (mype_spin_ == 0)
    {
        common_string.copy(buffer, std::string::npos);
        buffer[common_string.length()] = 0;
    }
    mpi_err = MPI_Bcast(buffer, size_str + 1, MPI_CHAR, 0, comm);
    if (mpi_err != MPI_SUCCESS)
    {
        MGMOL_MPI_ERROR("MPI_Bcast(char*, int) of size " << size_str << "!!!");
    }

    common_string.assign(&buffer[0], size_str);
    return mpi_err;
}

int MGmol_MPI::gather(
    double* sendbuf, int s_count, double* recvbuf, int recvbufsize, int root)
{
    return gatherImpl(sendbuf, s_count, recvbuf, recvbufsize, root);
}

int MGmol_MPI::gather(
    float* sendbuf, int s_count, float* recvbuf, int recvbufsize, int root)
{
    return gatherImpl(sendbuf, s_count, recvbuf, recvbufsize, root);
}

int MGmol_MPI::gather(
    int* sendbuf, int s_count, int* recvbuf, int recvbufsize, int root)
{
    return gatherImpl(sendbuf, s_count, recvbuf, recvbufsize, root);
}

int MGmol_MPI::allGather(
    std::vector<double>& sendbuf, std::vector<double>& recvbuf)
{
    return allGatherVectorImpl(sendbuf, recvbuf);
}

int MGmol_MPI::allGather(std::vector<int>& sendbuf, std::vector<int>& recvbuf)
{
    return allGatherVectorImpl(sendbuf, recvbuf);
}

int MGmol_MPI::allGather(
    double* sendbuf, int s_count, double* recvbuf, int recvbufsize)
{
    return allGatherImpl(sendbuf, s_count, recvbuf, recvbufsize);
}

int MGmol_MPI::allGather(
    float* sendbuf, int s_count, float* recvbuf, int recvbufsize)
{
    return allGatherImpl(sendbuf, s_count, recvbuf, recvbufsize);
}

int MGmol_MPI::allGather(
    int* sendbuf, int s_count, int* recvbuf, int recvbufsize)
{
    return allGatherImpl(sendbuf, s_count, recvbuf, recvbufsize);
}

int MGmol_MPI::allGatherImages(
    std::vector<double>& sendbuf, std::vector<double>& recvbuf)
{
    return allGatherImagesImpl(sendbuf, recvbuf);
}

int MGmol_MPI::allGatherImages(
    std::vector<int>& sendbuf, std::vector<int>& recvbuf)
{
    return allGatherImagesImpl(sendbuf, recvbuf);
}

int MGmol_MPI::allGatherImages(
    std::vector<short>& sendbuf, std::vector<short>& recvbuf)
{
    return allGatherImagesImpl(sendbuf, recvbuf);
}

int MGmol_MPI::allGatherV(
    std::vector<double>& sendbuf, std::vector<double>& recvbuf)
{
    return allGatherVImpl(sendbuf, recvbuf);
}

int MGmol_MPI::allGatherV(
    std::vector<float>& sendbuf, std::vector<float>& recvbuf)
{
    return allGatherVImpl(sendbuf, recvbuf);
}

int MGmol_MPI::allGatherV(std::vector<int>& sendbuf, std::vector<int>& recvbuf)
{
    return allGatherVImpl(sendbuf, recvbuf);
}

int MGmol_MPI::allGatherV(
    std::vector<short>& sendbuf, std::vector<short>& recvbuf)
{
    return allGatherVImpl(sendbuf, recvbuf);
}

int MGmol_MPI::allGatherV(
    std::vector<unsigned short>& sendbuf, std::vector<unsigned short>& recvbuf)
{
    return allGatherVImpl(sendbuf, recvbuf);
}

int MGmol_MPI::allGatherV(
    std::vector<std::string>& sendbuf, std::vector<std::string>& recvbuf)
{
    ////
    int vcount = (int)sendbuf.size();
    allreduce(&vcount, 1, MPI_SUM);

    int sendcount;
    int totchars;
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
    allGatherV(locstrlen, strLen);

    // convert string to char array
    //    vector<char>charStr(sendcount);
    std::vector<char> charStr_vec(sendcount);
    char* charStr = charStr_vec.data();
    int idx       = 0;
    for (std::vector<std::string>::iterator str = sendbuf.begin();
         str != sendbuf.end(); ++str)
    {
        std::string s = *str;
        memcpy(&charStr[idx], s.c_str(), s.size());
        idx += s.size();
    }
    assert(idx == sendcount);

    std::vector<int> recvcounts_vec(size_);
    int* recvcounts = recvcounts_vec.data();
    int mpi_err     = MPI_Allgather(
        &sendcount, 1, MPI_INT, recvcounts, 1, MPI_INT, comm_spin_);
    if (mpi_err != MPI_SUCCESS)
    {
        MGMOL_MPI_ERROR("MPI_Allgather in MGmol_MPI::allGatherV() !!!");
    }

    std::vector<int> displs_vec(size_);
    int* displs = displs_vec.data();
    displs[0]   = 0;
    totchars    = recvcounts[size_ - 1];
    for (int i = 1; i < size_; i++)
    {
        displs[i] = displs[i - 1] + recvcounts[i - 1];
        totchars += recvcounts[i - 1];
    }

    std::vector<char> recvdata_vec(totchars);
    char* recvdata = recvdata_vec.data();
    mpi_err = MPI_Allgatherv(&charStr[0], sendcount, MPI_CHAR, &recvdata[0],
        recvcounts, displs, MPI_CHAR, comm_spin_);
    if (mpi_err != MPI_SUCCESS)
    {
        MGMOL_MPI_ERROR("MPI_Allgatherv in MGmol_MPI::allGatherV() !!!");
    }

    // reset recvbuf
    recvbuf.clear();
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

    return mpi_err;
}

int MGmol_MPI::gatherV(
    std::vector<int>& sendbuf, std::vector<int>& recvbuf, const int root)
{
    return mgmol_tools::gatherV(sendbuf, recvbuf, root, comm_spin_);
}

int MGmol_MPI::gatherV(std::vector<std::string>& sendbuf,
    std::vector<std::string>& recvbuf, const int root)
{
    return mgmol_tools::gatherV(sendbuf, recvbuf, root, comm_spin_);
}

int MGmol_MPI::gatherV(
    std::vector<double>& sendbuf, std::vector<double>& recvbuf, const int root)
{
    return mgmol_tools::gatherV(sendbuf, recvbuf, root, comm_spin_);
}

int MGmol_MPI::scatter(
    double* sendbuf, int sendbufsize, double* recvbuf, int count, int root)
{
    return scatterImpl(sendbuf, sendbufsize, recvbuf, count, root);
}

int MGmol_MPI::scatter(
    float* sendbuf, int sendbufsize, float* recvbuf, int count, int root)
{
    return scatterImpl(sendbuf, sendbufsize, recvbuf, count, root);
}

int MGmol_MPI::scatter(
    int* sendbuf, int sendbufsize, int* recvbuf, int count, int root)
{
    return scatterImpl(sendbuf, sendbufsize, recvbuf, count, root);
}

void MGmol_MPI::split_allreduce_sums_float(float* array, const int nelements)
{
    splitAllreduceSumsImpl(array, nelements);
}

void MGmol_MPI::split_allreduce_sums_double(double* array, const int nelements)
{
    splitAllreduceSumsImpl(array, nelements);
}

void MGmol_MPI::split_allreduce_sums_int(int* array, const int nelements)
{
    splitAllreduceSumsImpl(array, nelements);
}

void MGmol_MPI::split_allreduce_sums_short(
    short int* array, const int nelements)
{
    splitAllreduceSumsImpl(array, nelements);
}
