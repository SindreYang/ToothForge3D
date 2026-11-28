#!/usr/bin/env bash
set -euo pipefail
# 只安装 PTv3 缺失依赖；使用预编译 wheel，保留现有 Torch 和 CUDA。
py="$TF_PYTHON"
export PATH="$(dirname "$py"):$PATH"
export MAX_JOBS=1
export CMAKE_BUILD_PARALLEL_LEVEL=1
export OMP_NUM_THREADS=1
out="$TF_PROJECT/wheels/ptv3-cp312-torch271-cu128-linux-x86_64"
mkdir -p "$out"
if "$py" -m pip --version >/dev/null 2>&1; then
  download=("$py" -m pip download)
  install=("$py" -m pip install --no-deps)
elif command -v uv >/dev/null 2>&1; then
  download=(uv run --no-project --python "$py" --with pip pip download)
  install=(uv pip install --python "$py" --no-deps)
else
  echo "::error::No pip or uv available."
  exit 1
fi
# 避免覆盖已有 spconv/cumm 发行版；已安装但无法导入时暴露实际报错。
"$py" -c 'import sys, torch; assert sys.version_info[:2]==(3,12); assert torch.__version__.startswith("2.7.1") and torch.version.cuda=="12.8"'
check_installed() {
  "$py" - "$1" <<'PY'
import importlib.metadata as m
import sys
try:
    m.version(sys.argv[1])
except m.PackageNotFoundError:
    raise SystemExit(1)
PY
}
ensure_wheel() {
  local package="$1" spec="$2" index="$3" folder="$out/$1"
  if check_installed "$package"; then
    echo "Existing dependency: $package"
    return
  fi
  mkdir -p "$folder"
  shopt -s nullglob
  local wheels=("$folder"/*.whl)
  if (( ${#wheels[@]} != 1 )); then
    if [[ -n "$index" ]]; then
      "${download[@]}" --only-binary=:all: --no-deps --no-index --find-links "$index" --dest "$folder" "$spec"
    else
      "${download[@]}" --only-binary=:all: --no-deps --dest "$folder" "$spec"
    fi
    wheels=("$folder"/*.whl)
  fi
  [[ "${#wheels[@]}" == 1 ]]
  if [[ -f "$folder/SHA256SUMS" ]]; then
    (cd "$folder" && sha256sum -c SHA256SUMS)
  else
    (cd "$folder" && sha256sum "$(basename "${wheels[0]}")" > SHA256SUMS)
  fi
  "${install[@]}" "${wheels[0]}"
}
ensure_wheel addict addict==2.4.0 ""
ensure_wheel torch-scatter torch-scatter==2.1.2+pt27cu128 https://data.pyg.org/whl/torch-2.7.1+cu128.html
# 优先复用 Sindre 扩展库 Release 1.0.0 的配套 CUDA12.8 Linux wheel。
if ! "$py" -c 'import importlib.util; raise SystemExit(0 if importlib.util.find_spec("spconv") else 1)'; then
  # 不升级已存在的公共库；仅补足 spconv/cumm 的 Python 运行依赖。
  ensure_wheel pccm pccm==0.4.16 ""
  ensure_wheel ccimport ccimport==0.4.4 ""
  ensure_wheel pybind11 pybind11 ""
  ensure_wheel fire fire ""
  ensure_wheel termcolor termcolor ""
  ensure_wheel lark lark ""
  ensure_wheel portalocker portalocker ""
  ensure_wheel ninja ninja ""
  release=https://github.com/SindreYang/sindre_ext/releases/download/1.0.0
  ensure_wheel cumm-cu128 "$release/cumm_cu128-0.9.1-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl" ""
  ensure_wheel spconv-cu128 "$release/spconv_cu128-2.4.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl" ""
fi
# Import and execute a tiny sparse convolution/scatter on CUDA, not a fake encoder.
"$py" - <<'PY'
import torch
import spconv.pytorch as spconv
import torch_scatter
from addict import Dict
from sindre.ai.vision3d.pointcloud_utils.point_transformerV3 import PointTransformerV3
with torch.no_grad():
    x=torch.ones((2,4), device="cuda")
    indices=torch.tensor([[0,0,0,0],[0,1,1,1]],dtype=torch.int32,device="cuda")
    sparse=spconv.SparseConvTensor(x,indices,[4,4,4],1)
    conv=spconv.SubMConv3d(4,4,3,padding=1,bias=False).cuda()
    result=conv(sparse).features
    assert result.shape==(2,4) and torch.isfinite(result).all()
    reduced=torch_scatter.scatter(x,torch.tensor([0,0],device="cuda"),dim=0,reduce="sum")
    assert torch.allclose(reduced,torch.full((1,4),2.,device="cuda"))
    torch.cuda.synchronize()
print("PTv3 native CUDA dependencies verified")
PY
