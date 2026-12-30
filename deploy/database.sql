-- 创建数据库、所有者与各进程的登录账号。由数据库管理员在安装前执行一次；更换口令时改好环境变量再执行。
-- 口令来自环境变量 owner_password、admin_password、api_password、worker_password、executor_password。
-- 执行方法见 docs/10-容器化安装部署方案.md 第 5 节。
\set ON_ERROR_STOP on
\getenv owner_password owner_password
\getenv admin_password admin_password
\getenv api_password api_password
\getenv worker_password worker_password
\getenv executor_password executor_password

-- 权限角色。预先创建后，执行迁移的所有者就不需要创建角色的权限。
SELECT format('CREATE ROLE %I NOLOGIN', name)
FROM unnest(ARRAY['aw_api', 'aw_worker', 'aw_executor', 'aw_admin']) AS name
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = name) \gexec

-- 登录账号，每个进程只继承自己的权限角色。
SELECT format('CREATE ROLE %I LOGIN IN ROLE %I', 'svc_' || name, 'aw_' || name)
FROM unnest(ARRAY['api', 'worker', 'executor', 'admin']) AS name
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'svc_' || name) \gexec
SELECT 'CREATE ROLE aw_owner LOGIN'
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'aw_owner') \gexec

ALTER ROLE aw_owner PASSWORD :'owner_password';
ALTER ROLE svc_admin PASSWORD :'admin_password';
ALTER ROLE svc_api PASSWORD :'api_password';
ALTER ROLE svc_worker PASSWORD :'worker_password';
ALTER ROLE svc_executor PASSWORD :'executor_password';

SELECT 'CREATE DATABASE agentweft OWNER aw_owner ENCODING ''UTF8'' TEMPLATE template0'
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = 'agentweft') \gexec
