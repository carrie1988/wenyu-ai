#!/bin/bash
# 在树莓派上安装单机 k3s，以 root 执行。可以重复执行。
# 文件从国内镜像下载，与 GitHub 官方发布的校验值核对后才使用。
set -euo pipefail

VERSION=v1.37.4+k3s1
MIRROR=https://rancher-mirror.rancher.cn/k3s/v1.37.4-k3s1
SCRIPT=https://cdn.jsdelivr.net/gh/k3s-io/k3s@v1.37.4%2Bk3s1/install.sh
BINARY_SHA=01b36617b995c4f796072a711c52eb82631cb7340e0de07884b80ff6125118f0
IMAGES_SHA=704eedef51870c337510e5c39691617f5569d6650409715df4e0c49c3e7f2999
SCRIPT_SHA=ed01f89fd977bf20ac1516bbebf8370bf3ddbaa55dac8aba610956a4c78cc00b
HERE=$(cd "$(dirname "$0")" && pwd)
CACHE=/var/cache/k3s-install

# 树莓派系统默认关闭内存 cgroup，没有它 k3s 无法启动。
if ! grep -qw memory /sys/fs/cgroup/cgroup.controllers; then
    echo "请在 /boot/firmware/cmdline.txt 的同一行末尾加上 cgroup_memory=1 cgroup_enable=memory，重启后再执行" >&2
    exit 1
fi

# 下载一个文件并核对校验值，已经下载过的直接使用。
fetch() {
    local url=$1 file=$CACHE/$2 sha=$3
    echo "$sha  $file" | sha256sum --check --status 2>/dev/null && return
    curl --fail --silent --show-error --location --retry 3 --output "$file" "$url"
    echo "$sha  $file" | sha256sum --check
}

mkdir -p "$CACHE" /etc/rancher/k3s /var/lib/rancher/k3s/agent/images
fetch "$MIRROR/k3s-arm64" k3s "$BINARY_SHA" &
fetch "$MIRROR/k3s-airgap-images-arm64.tar.gz" images.tar.gz "$IMAGES_SHA" &
fetch "$SCRIPT" install.sh "$SCRIPT_SHA" &
for job in $(jobs -p); do wait "$job"; done

install -m 0755 "$CACHE/k3s" /usr/local/bin/k3s
install -m 0644 "$CACHE/images.tar.gz" /var/lib/rancher/k3s/agent/images/k3s-airgap-images-arm64.tar.gz
install -m 0644 "$HERE/config.yaml" "$HERE/registries.yaml" /etc/rancher/k3s/
INSTALL_K3S_SKIP_DOWNLOAD=true INSTALL_K3S_VERSION=$VERSION sh "$CACHE/install.sh"
k3s kubectl wait --for=condition=Ready node --all --timeout=120s
