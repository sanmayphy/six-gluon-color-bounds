#!/bin/bash
# Build the |M|^2 / colour-diagonal driver (dump_me) for an MG5 standalone process on this macOS.
# Homebrew gfortran needs an explicit deployment target and SDK path here (see build_dump.sh).
set -e
export MACOSX_DEPLOYMENT_TARGET=15.0
export SDKROOT=$(xcrun --sdk macosx --show-sdk-path)
cd "$1"
FFLAGS="-O2 -w -fPIC -ffixed-line-length-132"
gfortran $FFLAGS -c matrix_jamp.f -o matrix_jamp.o
gfortran $FFLAGS -c dump_me.f -o dump_me.o
gfortran $FFLAGS -o dump_me matrix_jamp.o dump_me.o -L../../lib/ -ldhelas -lmodel
echo "built $1/dump_me"
