#!/usr/bin/env bash
# AutoRLBench environment manifest -- source-built layer
# image_stack: verl-vllm0.24.0-torch2.11.0-flashattn2.8.3-cu130-py3.12
# image: verlai/verl:vllm024.dev2@sha256:b867883b0dd011363e69ab2ab344922a28c5bd0409e2a324e3ee70fb27ca7543
#
# These packages do not install from PyPI at the image's exact builds and must
# be compiled (except the megatron family, pure Python). Commands mirror the
# upstream recipe, verl docker/Dockerfile.stable.vllm, with every git package
# pinned to the commit recorded inside the image (pip freeze / direct_url.json).
#
# Prerequisites (see manifest.md):
#   - Ubuntu 24.04 (glibc 2.39), Python 3.12
#   - CUDA 13.0 toolkit with nvcc on PATH or at /usr/local/cuda (apt
#     cuda-toolkit-13-0, or the NVIDIA pip cuda-toolkit==13.0.2 wheels)
#   - gcc/g++ 13, git, ninja
#   - requirements.txt already installed (this script needs torch in place to
#     build extensions against it)
#
# Usage:
#   TORCH_CUDA_ARCH_LIST="9.0;10.0" bash build-sources.sh
#
# TORCH_CUDA_ARCH_LIST controls which GPU arch the kernels are compiled for.
# The image was built with "9.0;10.0" (H100/H200 + B200). On a different GPU,
# set yours, e.g. "8.9" for RTX 4090, "9.0" for A800/H800/H100, "12.0" for
# B100-class. Leaving it unset lets torch pick from the visible GPU.

set -euo pipefail

: "${TORCH_CUDA_ARCH_LIST:=9.0;10.0}"
export TORCH_CUDA_ARCH_LIST
export MAX_JOBS="${MAX_JOBS:-32}"
# nvshmem (needed by DeepEP) arrives as a pip wheel via requirements.txt
NVSHMEM_DIR="${NVSHMEM_DIR:-$(python3 -c 'import nvidia.nvshmem, os; print(os.path.dirname(nvidia.nvshmem.__file__))')}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

echo "== source layer: TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST MAX_JOBS=$MAX_JOBS"

# ---------------------------------------------------------------------------
# 1. flash-attn 2.8.3
#    PyPI has only the sdist at this version (no wheels), so it is always a
#    source build. Same command as the upstream recipe.
#    ~30-60 min of compilation.
# ---------------------------------------------------------------------------
export FLASH_ATTENTION_FORCE_BUILD=TRUE
pip install -v --no-build-isolation flash-attn==2.8.3
unset FLASH_ATTENTION_FORCE_BUILD

# ---------------------------------------------------------------------------
# 2. apex @ NVIDIA/apex 6424da3b (commit recorded in the image; the upstream
#    Dockerfile floats HEAD). Must build the CUDA extensions -- a plain
#    "pip install git+..." silently produces a CPU-only apex.
# ---------------------------------------------------------------------------
MAX_JOBS=256 pip install -v --disable-pip-version-check --no-build-isolation \
    --config-settings "--build-option=--cpp_ext" \
    --config-settings "--build-option=--cuda_ext" \
    "git+https://github.com/NVIDIA/apex.git@6424da3b4faa6c8f062da4a48c424fff3f02d42d"

# ---------------------------------------------------------------------------
# 3. transformer_engine v2.16.1 (git commit c9877beb, tag v2.16.1)
# ---------------------------------------------------------------------------
NVTE_FRAMEWORK=pytorch MAX_JOBS=256 NVTE_BUILD_THREADS_PER_JOB=4 \
    pip install --no-build-isolation \
    "git+https://github.com/NVIDIA/TransformerEngine.git@c9877beb87ad7e711e1869dd0b5062167ede447a"

# ---------------------------------------------------------------------------
# 4. megatron family -- pure Python, no compilation, but installed with
#    --no-deps exactly as upstream does (their deps would otherwise pull
#    PyPI-built transformer-engine/apex over the ones built above).
# ---------------------------------------------------------------------------
pip install --no-deps --no-build-isolation \
    "git+https://github.com/NVIDIA-NeMo/Megatron-Bridge.git@c973cb5b30e58dbe5dc6b7ce13efa1df1cf1e232"   # r0.5.0
pip install --no-deps --no-build-isolation \
    "git+https://github.com/NVIDIA/Megatron-LM.git@ba7b5ebce12af60627a80985792a1449ce45f46c"            # core_v0.18.0
pip install "git+https://github.com/ISEEKYAN/mbridge.git@a61943d7fcb34a190471cfeb0a0eb8bbda621ddf"

# ---------------------------------------------------------------------------
# 5. DeepEP 1.2.1 (hybrid-ep branch @ 3f601f7ac1c0...)
#    Installed with "python setup.py install" -- that is why the image carries
#    an .egg on sys.path rather than a normal wheel install.
#    gdrcopy is needed for the RDMA path only; single-node (NVLink) builds
#    work without it -- set BUILD_GDRCOPY=1 to include it.
# ---------------------------------------------------------------------------
if [ "${BUILD_GDRCOPY:-0}" = "1" ]; then
    git clone -b v2.5.1 https://github.com/NVIDIA/gdrcopy.git "$WORK/gdrcopy"
    (cd "$WORK/gdrcopy" && make prefix=/usr/local lib_install)
fi
git clone -b hybrid-ep https://github.com/deepseek-ai/DeepEP.git "$WORK/DeepEP"
(
    cd "$WORK/DeepEP"
    git checkout 3f601f7ac1c062c46502646ff04c535013bfca00
    export NVSHMEM_DIR
    export LD_LIBRARY_PATH="${NVSHMEM_DIR}/lib:${LD_LIBRARY_PATH:-}"
    export PATH="${NVSHMEM_DIR}/bin:$PATH"
    # upstream creates this symlink the pip nvshmem layout lacks
    ln -sf libnvshmem_host.so.3 libnvshmem_host.so 2>/dev/null || true
    ( cd "${NVSHMEM_DIR}/lib" && ln -sf libnvshmem_host.so.3 libnvshmem_host.so ) 2>/dev/null || true
    CUDA_TARGET=$(uname -m | sed 's/aarch64/sbsa-linux/;s/x86_64/x86_64-linux/')
    export CPATH="/usr/local/cuda/targets/${CUDA_TARGET}/include/cccl:${CPATH:-}"
    python setup.py install
)

# ---------------------------------------------------------------------------
# 6. FlashMLA @ deepseek-ai/FlashMLA b7643bd5 (with submodules)
# ---------------------------------------------------------------------------
git clone --recurse-submodules https://github.com/deepseek-ai/FlashMLA.git "$WORK/flash-mla"
( cd "$WORK/flash-mla" && git checkout b7643bd54521f563b839b98289b5cd048c062ba2 \
    && pip install -v --no-build-isolation . )

# ---------------------------------------------------------------------------
# 7. fast_hadamard_transform @ Dao-AILab/fast-hadamard-transform e7706faf
# ---------------------------------------------------------------------------
git clone https://github.com/Dao-AILab/fast-hadamard-transform.git "$WORK/fast-hadamard-transform"
( cd "$WORK/fast-hadamard-transform" && git checkout e7706faf8d1c3b9f241e36860640ad1dac644ede \
    && pip install -v --no-build-isolation . )

echo "== source layer done"
