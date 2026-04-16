#!/usr/bin/env bash
set -euo pipefail

WORKDIR="/aifs4su/guhao/MTP"
OUT="${WORKDIR}/mtp_bundle_$(date +%F).zip"

cd "$WORKDIR"

# 递归打包这三个目录；忽略 slime/logs
zip -r "$OUT" \
  "Megatron-LM" "sglang" "slime" \
  -x "slime/logs" \
  -x "slime/logs/*" \
  -x "slime/logs/**" || {
    echo "zip 失败：请确认 zip 已安装，且目录名无误。"
    exit 1
  }

echo "Created: $OUT"