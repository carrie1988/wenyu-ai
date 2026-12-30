# 部署到 k3s 调测节点

在一台 ARM64 Linux 机器（已在树莓派 5、Debian 13 上验证）上运行公告示例的全部组件，用于调测。它不是生产方案：数据库只有一个副本，用户名就是登录凭据，模型与下游都是模拟的。生产要求见[部署、安全与运维设计](../docs/06-部署安全与运维设计.md)。

| 文件 | 内容 |
|---|---|
| [k3s/](k3s/) | 安装 k3s：版本、校验值、国内镜像加速 |
| [Dockerfile](Dockerfile) | 平台镜像（接口、Worker、执行器共用）与模拟器镜像 |
| [k8s/](k8s/) | 常驻组件；`jobs/` 是迁移与发布两个一次性任务 |
| [release.sh](release.sh) | 在节点上构建镜像，依次迁移、登记版本、更新组件 |

## 准备节点（只做一次）

1. 树莓派默认关闭内存 cgroup。在 `/boot/firmware/cmdline.txt` 的**同一行**末尾加上 `cgroup_memory=1 cgroup_enable=memory`，然后重启。
2. 安装构建工具：`apt install --no-install-recommends buildah netavark crun rsync`。
3. 把 `deploy/k3s/` 复制到节点，以 root 执行 `install.sh`。网卡不是 `wlan0` 时，先修改 `config.yaml`。

## 发布

```bash
just deploy root@节点地址
```

可以重复执行。镜像标签取自镜像内容，没有变化的组件不会重启。首次部署时生成数据库口令，只保存在集群的 `agentweft-db` 中。

更换 `Catalog` 的版本号之前，先让未完成的长任务结束或取消。这里只保留一个版本的 Worker，新版本不会领取旧版本的任务，它们会一直排队，直到重新发布旧版本。

## 访问

接口只在集群内开放，通过 SSH 隧道访问：

```bash
NODE=root@节点地址
API=$(ssh $NODE k3s kubectl -n agentweft get svc api -o 'jsonpath={.spec.clusterIP}')
SIM=$(ssh $NODE k3s kubectl -n agentweft get svc downstream -o 'jsonpath={.spec.clusterIP}')
ssh -N -L 8720:$API:8720 -L 8710:$SIM:8710 $NODE
```

保持隧道打开，接口文档在 http://127.0.0.1:8720/docs ，模拟器在 http://127.0.0.1:8710/docs 。操作步骤与[仓库说明](../README.md)的"试一次完整流程"相同，把套接字换成这两个地址即可。

模拟模型只回显文字，不会调用工具，因此 `notice-assistant` 与 `notice-drafting` 会以"模型多次给出无效的工具调用"结束，接入真实模型后才能使用。

## 日常操作（在节点上执行）

```bash
alias k='k3s kubectl -n agentweft'
k get pods                                   # 状态
k logs -f deployment/worker --all-pods       # 日志，也可以是 api、executor、downstream
k exec -it postgres-0 -- psql -U aw_owner -d agentweft
k rollout restart deployment/worker          # 重启
k3s kubectl delete namespace agentweft       # 删除全部组件和数据，不可恢复
```
