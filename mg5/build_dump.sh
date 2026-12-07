#!/bin/bash
# Build the JAMP-dumping driver for an MG5 standalone process on this macOS:
# Homebrew gfortran needs an explicit deployment target and SDK path here.
set -e
export MACOSX_DEPLOYMENT_TARGET=15.0
export SDKROOT=$(xcrun --sdk macosx --show-sdk-path)
cd "$1"
FFLAGS="-O2 -w -fPIC -ffixed-line-length-132"
gfortran $FFLAGS -c matrix_jamp.f -o matrix_jamp.o
gfortran $FFLAGS -c dump_jamps.f -o dump_jamps.o
gfortran $FFLAGS -o dump_jamps matrix_jamp.o dump_jamps.o -L../../lib/ -ldhelas -lmodel
echo "built $1/dump_jamps"
