#!/usr/bin/env bash
set -euo pipefail

CSRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CANN_DIR="${CANN_DIR:-/usr/local/Ascend/cann-9.0.0}"
PYTHON_BIN="${PYTHON:-/data/envs/duet/bin/python}"

export PATH="$CANN_DIR/bin:$CANN_DIR/compiler/ccec_compiler/bin:$PATH"
export LD_LIBRARY_PATH="$CANN_DIR/lib64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"

TUPLE_H=$(find -L "$CANN_DIR/aarch64-linux" -path "*/include/utils/std/tuple.h" | head -n 1)
ASCENDC_ROOT="${TUPLE_H%/include/utils/std/tuple.h}"

bisheng -x cce -O3 -std=c++17 \
  --cce-aicore-arch=dav-c220-vec \
  -fPIC \
  -I"$ASCENDC_ROOT" \
  -I"$CANN_DIR/aarch64-linux/ascendc/include/basic_api" \
  -I"$CANN_DIR/aarch64-linux/ascendc/include/basic_api/impl" \
  -I"$CANN_DIR/aarch64-linux/ascendc/include/basic_api/interface" \
  -I"$CANN_DIR/aarch64-linux/include" \
  -c "$CSRC_DIR/duet_raw_l1_kernel.cpp" -o "$CSRC_DIR/duet_raw_l1_kernel.o"

PY_INC=$("$PYTHON_BIN" -c "import sysconfig; print(sysconfig.get_paths()['include'])")
TORCH_DIR=$("$PYTHON_BIN" -c "import torch, pathlib; print(pathlib.Path(torch.__file__).parent)")
TNPU_DIR=$("$PYTHON_BIN" -c "import torch_npu, pathlib; print(pathlib.Path(torch_npu.__file__).parent)")
ABI_FLAG=$("$PYTHON_BIN" -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")

g++ -O3 -std=c++17 -shared -fPIC \
  -D_GLIBCXX_USE_CXX11_ABI="$ABI_FLAG" \
  -DTORCH_EXTENSION_NAME=duet_raw_l1_ext \
  -I"$PY_INC" \
  -I"$TORCH_DIR/include" \
  -I"$TORCH_DIR/include/torch/csrc/api/include" \
  -I"$TNPU_DIR/include" \
  -I"$CANN_DIR/aarch64-linux/include" \
  "$CSRC_DIR/duet_raw_l1_bridge.cpp" "$CSRC_DIR/duet_raw_l1_kernel.o" \
  -L"$TORCH_DIR/lib" -ltorch -ltorch_cpu -ltorch_python -lc10 \
  -L"$TNPU_DIR/lib" -ltorch_npu \
  -L"$CANN_DIR/lib64" -L/usr/local/Ascend/driver/lib64/driver -lascendcl -lruntime \
  -Wl,-rpath,"$TORCH_DIR/lib:$TNPU_DIR/lib:$CANN_DIR/lib64:/usr/local/Ascend/driver/lib64/driver" \
  -o "$CSRC_DIR/duet_raw_l1_ext.so"

rm -f "$CSRC_DIR/duet_raw_l1_kernel.o"
echo "Built $CSRC_DIR/duet_raw_l1_ext.so"
