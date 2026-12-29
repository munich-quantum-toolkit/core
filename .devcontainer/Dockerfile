FROM mcr.microsoft.com/devcontainers/base:ubuntu26.04

# Installs the basic underlying framework
RUN apt-get -y update && \
    apt-get install -y --no-install-recommends clang clangd clang-tools lld

# Copy uv and uvx binaries from the official image and make them accessible to all users
COPY --from=ghcr.io/astral-sh/uv:0.13.4 /uv /uvx /usr/local/bin/

# Store tool binaries and environments in system-wide locations
ENV UV_TOOL_BIN_DIR=/usr/local/bin
ENV UV_TOOL_DIR=/opt/uv/tools

# Install the latest versions of cmake, ninja, and prek
RUN uv tool install cmake && \
    uv tool install ninja && \
    uv tool install prek

# Install the prebuilt LLVM/MLIR toolchain with setup-mlir
RUN mkdir -p /tmp/setup-mlir && \
    curl -LsSf https://github.com/munich-quantum-software/setup-mlir/archive/65f055e2cceb6ddd5d2a2325b7b6d48cadd13dbb.tar.gz | tar -xz -C /tmp/setup-mlir --strip-components=1
RUN bash /tmp/setup-mlir/installation/setup-mlir.sh -v 23.1.8 -p /opt/llvm && rm -rf /tmp/setup-mlir
