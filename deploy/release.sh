#!/bin/bash
# 在 k3s 节点上构建镜像并发布，以 root 执行。由 `just deploy` 同步源码后调用，可以重复执行。
set -euo pipefail
cd "$(dirname "$0")/.."

NAMESPACE=agentweft
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
kube() { k3s kubectl --namespace "$NAMESPACE" "$@"; }

# 构建一个镜像并导入集群。标签取自镜像内容，内容不变时标签不变，不会触发重启。
build() {
    local target=$1 name=localhost/agentweft-$1 id tag
    buildah build --quiet --layers --network host --file deploy/Dockerfile --target "$target" \
        --build-arg DOCKER_HUB=docker.m.daocloud.io --build-arg GHCR=ghcr.m.daocloud.io \
        --build-arg PYPI_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple \
        --build-arg PYPI_FILES=https://pypi.tuna.tsinghua.edu.cn \
        --iidfile "$WORK/$target.id" . >"$WORK/$target.log" 2>&1 || { cat "$WORK/$target.log" >&2; return 1; }
    id=$(<"$WORK/$target.id")
    id=${id#sha256:}
    tag=${id:0:12}
    if ! k3s ctr images ls --quiet | grep --fixed-strings --line-regexp --quiet "$name:$tag"; then
        buildah push --quiet "$id" "docker-archive:$WORK/$target.tar:$name:$tag"
        k3s ctr images import "$WORK/$target.tar" >/dev/null
    fi
    echo "$tag" >"$WORK/$target.tag"
}

# 执行一次性任务，失败时输出日志。
run_job() {
    kube delete job "$1" --ignore-not-found >/dev/null
    sed "s/PLATFORM_TAG/$PLATFORM_TAG/" "deploy/k8s/jobs/$1.yaml" | kube apply -f - >/dev/null
    if ! kube wait --for=condition=Complete "job/$1" --timeout=120s >/dev/null; then
        kube logs "job/$1" --all-containers --prefix >&2
        return 1
    fi
    kube logs "job/$1" --all-containers
}

echo "构建镜像"
build simulator & simulator=$!
build platform & platform=$!
wait "$simulator"
wait "$platform"
PLATFORM_TAG=$(<"$WORK/platform.tag")
SIMULATOR_TAG=$(<"$WORK/simulator.tag")

echo "准备命名空间与数据库口令"
k3s kubectl create namespace "$NAMESPACE" --dry-run=client -o yaml | k3s kubectl apply -f - >/dev/null
# 口令只在首次部署时生成，只保存在集群中。
if ! kube get secret agentweft-db >/dev/null 2>&1; then
    options=()
    for role in owner api worker executor admin; do
        openssl rand -hex 24 | tr -d '\n' >"$WORK/$role"
        options+=("--from-file=$role=$WORK/$role")
    done
    kube create secret generic agentweft-db "${options[@]}" >/dev/null
fi

echo "迁移数据库"
kube apply -f deploy/k8s/postgres.yaml >/dev/null
kube rollout status statefulset/postgres --timeout=180s
run_job migrate

# 必须在更新组件之前：实例绑定有增减时，新进程读不懂旧配置，会把应用当作已停用；
# 运行中的旧进程则沿用已读到的配置。发布被拒绝时，组件也还没有改动。
echo "登记发布版本"
run_job publish

echo "部署组件：平台 $PLATFORM_TAG，模拟器 $SIMULATOR_TAG"
k3s kubectl kustomize deploy/k8s |
    sed -e "s/PLATFORM_TAG/$PLATFORM_TAG/" -e "s/SIMULATOR_TAG/$SIMULATOR_TAG/" | kube apply -f - >/dev/null
for name in downstream api worker executor; do
    kube rollout status "deployment/$name" --timeout=120s
done

kube get pods
