#!/bin/bash
# 为自带的数据库做一次基础备份，并清理过期的备份与归档日志。由主机的定时任务每天执行。
# 用法：backup.sh [保留天数，默认 14]。恢复方法见 docs/10-容器化安装部署方案.md 第 10 节。
set -euo pipefail
cd "$(dirname "$0")"

KEEP_DAYS=${1:-14}
NAME=$(date -u +%Y%m%dT%H%M%SZ)

# 先写到临时目录，完成后才改名，中断时不会留下看似可用的备份。
docker compose exec -T -e NAME="$NAME" -e KEEP_DAYS="$KEEP_DAYS" postgres bash -euo pipefail -s <<'IN_CONTAINER'
cd /backup/base
rm -rf ./*.part
pg_basebackup -U postgres -D "$NAME.part" --format=tar --gzip --wal-method=stream --checkpoint=fast
mv "$NAME.part" "$NAME"
find . -mindepth 1 -maxdepth 1 -mtime +"$KEEP_DAYS" -exec rm -rf {} +
# 早于最旧一份备份的归档日志不再有用。
oldest=$(ls -d ./*Z | head -n 1)
start=$(tar -xzOf "$oldest/base.tar.gz" backup_label | sed -n 's/^START WAL LOCATION: .*(file \(.*\))$/\1/p')
pg_archivecleanup /backup/wal "$start"
echo "备份完成：$NAME，保留 $(ls -d ./*Z | wc -l) 份"
IN_CONTAINER
