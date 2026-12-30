#/bin/bash
export OMPI_HOME=/usr/local/openmpi/openmpi-5.0.7
export BOOST_ROOT=/home/q8j/software/boost/1.86.0

export PATH="$OMPI_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$OMPI_HOME/lib:${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH=${BOOST_ROOT}/lib:$LD_LIBRARY_PATH

MGMOL_ROOT=`pwd`

BUILD_DIR=${MGMOL_ROOT}/build
mkdir -p ${BUILD_DIR}
cd ${BUILD_DIR}

# call cmake
cmake -DCMAKE_INSTALL_PREFIX=${INSTALL_DIR} \
      -DMPI_C_COMPILER="$OMPI_HOME/bin/mpicc" \
      -DMPI_CXX_COMPILER="$OMPI_HOME/bin/mpicxx" \
      -DMPI_Fortran_COMPILER="$OMPI_HOME/bin/mpifort" \
      -DCMAKE_BUILD_TYPE="Release" \
      -DMPIEXEC_NUMPROC_FLAG="-np" \
      -DMPIEXEC_PREFLAGS="--oversubscribe" \
      -DMGMOL_WITH_CLANG_FORMAT=OFF \
      -DHDF5_ROOT="$HOME/software/hdf5" \
      -DBOOST_ROOT="$BOOST_ROOT" \
      -DMGMOL_USE_HDF5P=ON \
      -DMGMOL_WITH_SCALAPACK=OFF \
      ..

# call make install
make -j 4
make install
