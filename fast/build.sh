#!/usr/bin/env bash
# Gets and patches RocketSim (MIT) once, compiles it once, then compiles the engine.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p build/rs
RS=third_party/RocketSim
if [ ! -d $RS ]; then
  git clone -q "${ROCKETSIM:-https://github.com/ZealanL/RocketSim}" $RS.tmp
  git -C $RS.tmp checkout -q c2baacb8f4b441dd8505e63c2aeb5a1679b60b02
  git -C $RS.tmp apply "$PWD/patches/rocketsim-uninitialised-contact.patch"
  mv $RS.tmp $RS
fi
F="-O3 -march=native -fno-math-errno"
[ -f build/rs/libRocketSim.a ] || (cd build/rs && cmake ../../third_party/RocketSim -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="$F" -DCMAKE_POSITION_INDEPENDENT_CODE=ON && make -j8)
g++ -std=c++20 $F -fPIC -shared -fopenmp -Ithird_party/RocketSim/src engine.cpp build/rs/libRocketSim.a -o build/libengine.so
