#!/usr/bin/env bash
set -euo pipefail

TAG="${1:-v1.0-round1}"
BASE_URL="https://github.com/repeaterdroid/dsv41-loop-rft/releases/download/${TAG}"
OUT_DIR="${2:-./downloaded_adapters}"
mkdir -p "${OUT_DIR}"

for pkg in dsv41-loop-r1-t2-loop.tar.gz dsv41-loop-r1-t1-ctrl.tar.gz; do
    echo "[download] ${BASE_URL}/${pkg}"
    curl -fL --progress-bar "${BASE_URL}/${pkg}" -o "${OUT_DIR}/${pkg}"
done

echo "[verify] Checking SHA256 checksums..."
(
    cd "${OUT_DIR}"
    curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o SHA256SUMS.txt
    grep '\.tar\.gz$' SHA256SUMS.txt | sha256sum -c -
    tar -xzf dsv41-loop-r1-t2-loop.tar.gz
    tar -xzf dsv41-loop-r1-t1-ctrl.tar.gz
    sha256sum -c SHA256SUMS.txt
)
echo "[done] Verified adapters unpacked into ${OUT_DIR}/"
