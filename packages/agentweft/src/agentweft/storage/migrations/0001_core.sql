-- AgentWeft 核心表。PostgreSQL 16 及以上。
--
-- 约定
--   1. 状态变化只能通过 0002_functions.sql 中的函数完成，运行角色没有直接写表的权限。
--   2. 同一事务需要锁定多类行时，固定按“动作 → 审批 → 任务”的顺序，避免死锁。
--   3. 时间一律使用 timestamptz；租约判断使用 clock_timestamp()，不使用事务开始时间。

CREATE SCHEMA agentweft;

-- 运行角色，由部署时创建的登录账号继承。角色属于整个数据库集群，已存在时跳过。
DO $$
DECLARE role_name text;
BEGIN
    FOREACH role_name IN ARRAY ARRAY['aw_api', 'aw_worker', 'aw_executor', 'aw_admin'] LOOP
        IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = role_name) THEN
            EXECUTE format('CREATE ROLE %I NOLOGIN', role_name);
        END IF;
    END LOOP;
END $$;

-- 不可变发布版本。manifest 是应用、工具、动作与模型角色的声明摘要，
-- 用来发现同一版本号对应了不同接口。代码与提示词由镜像固定，不在这里记录。
CREATE TABLE agentweft.releases (
    release_id      text PRIMARY KEY,
    app_id          text NOT NULL,
    manifest        jsonb NOT NULL,
    manifest_digest text NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT clock_timestamp()
);

-- 应用实例：把一个应用发布给一个租户，并绑定模型与下游。config 只存引用，不存凭据，
-- 因此各运行角色都可以读取全部实例，在内存中缓存。
CREATE TABLE agentweft.app_instances (
    tenant_id      text NOT NULL,
    instance_id    text NOT NULL,
    release_id     text NOT NULL REFERENCES agentweft.releases,
    config         jsonb NOT NULL DEFAULT '{}',
    config_version bigint NOT NULL DEFAULT 1,
    -- 同时处于 running 的任务上限。
    max_running    integer NOT NULL CHECK (max_running > 0),
    -- 排队上限，超过后受理返回“过载”。
    max_queued     integer NOT NULL CHECK (max_queued > 0),
    enabled        boolean NOT NULL DEFAULT true,
    PRIMARY KEY (tenant_id, instance_id)
);

-- 停用开关。存在一行即表示停用；动作执行器每次领取前直接查询，不使用缓存。
CREATE TABLE agentweft.switches (
    tenant_id   text NOT NULL,
    kind        text NOT NULL CHECK (kind IN ('tool', 'operation', 'skill', 'model')),
    name        text NOT NULL,
    disabled_by text NOT NULL,
    reason      text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (tenant_id, kind, name)
);

-- 写动作连接器登记。没有真实联调证据的连接器不能登记为生产环境。
CREATE TABLE agentweft.connectors (
    operation    text NOT NULL,
    environment  text NOT NULL CHECK (environment IN ('simulator', 'staging', 'production')),
    recovery     text NOT NULL CHECK (recovery IN ('idempotent_key', 'lookup', 'manual')),
    -- 请求发出后下游最迟多久会生效；此前查不到不能判定为未生效。
    settle       interval NOT NULL CHECK (settle >= interval '0'),
    evidence_ref text,
    PRIMARY KEY (operation, environment),
    CONSTRAINT production_needs_evidence
        CHECK (environment <> 'production' OR evidence_ref IS NOT NULL)
);

-- 持久任务。
CREATE TABLE agentweft.runs (
    tenant_id           text NOT NULL,
    run_id              uuid NOT NULL DEFAULT gen_random_uuid(),
    instance_id         text NOT NULL,
    release_id          text NOT NULL REFERENCES agentweft.releases,
    config_version      bigint NOT NULL,
    subject_id          text NOT NULL,
    -- 登录会话或用户断言的引用，恢复时据此重新查询权限；不是令牌。
    auth_ref            text NOT NULL,
    parent_run_id       uuid,
    -- W3C traceparent。等待、恢复和更换 Worker 后仍接在同一条链路上。
    trace_parent        text,
    request_key         text NOT NULL,
    input               jsonb NOT NULL,
    input_digest        text NOT NULL,
    state               text NOT NULL DEFAULT 'queued'
        CHECK (state IN ('queued', 'running', 'waiting', 'succeeded', 'failed', 'cancelled')),
    lease_epoch         bigint NOT NULL DEFAULT 0,
    lease_owner         text,
    lease_until         timestamptz,
    available_at        timestamptz NOT NULL DEFAULT clock_timestamp(),
    cancel_requested_at timestamptz,
    last_seq            bigint NOT NULL DEFAULT 0,
    -- 最近写入的一批事件，用来识别应答丢失后的重发。
    last_batch          uuid,
    -- 因租约过期被接管的次数；超过上限判定任务会使进程崩溃，直接失败。
    takeovers           integer NOT NULL DEFAULT 0,
    -- 内核跨次执行携带的数据：预算用量、失败重试次数、固定的 Skill 版本。
    carried             jsonb NOT NULL DEFAULT '{}',
    output              jsonb,
    error               jsonb,
    created_at          timestamptz NOT NULL DEFAULT clock_timestamp(),
    finished_at         timestamptz,
    PRIMARY KEY (tenant_id, run_id),
    UNIQUE (tenant_id, instance_id, subject_id, request_key),
    FOREIGN KEY (tenant_id, instance_id) REFERENCES agentweft.app_instances,
    CONSTRAINT lease_only_when_running CHECK (
        (state = 'running') = (lease_owner IS NOT NULL AND lease_until IS NOT NULL)),
    CONSTRAINT finished_only_when_terminal CHECK (
        (state IN ('succeeded', 'failed', 'cancelled')) = (finished_at IS NOT NULL)),
    CONSTRAINT success_has_output CHECK (state <> 'succeeded' OR output IS NOT NULL)
);
CREATE INDEX runs_queue ON agentweft.runs (tenant_id, instance_id, available_at)
    WHERE state = 'queued';
-- 不包含 lease_until，续租更新才能避免维护索引。
CREATE INDEX runs_running ON agentweft.runs (tenant_id, instance_id) WHERE state = 'running';
-- 供数据清理按结束时间查找。
CREATE INDEX runs_finished ON agentweft.runs (finished_at) WHERE finished_at IS NOT NULL;

-- 对外事件，任务内序号连续。
CREATE TABLE agentweft.run_events (
    tenant_id  text NOT NULL,
    run_id     uuid NOT NULL,
    seq        bigint NOT NULL,
    kind       text NOT NULL,
    payload    jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (tenant_id, run_id, seq),
    FOREIGN KEY (tenant_id, run_id) REFERENCES agentweft.runs ON DELETE CASCADE
);

-- 写动作账本。
CREATE TABLE agentweft.actions (
    tenant_id        text NOT NULL,
    action_id        uuid NOT NULL DEFAULT gen_random_uuid(),
    -- 由工具网关（例如 Dify）发起时没有任务。
    run_id           uuid,
    instance_id      text NOT NULL,
    subject_id       text NOT NULL,
    auth_ref         text NOT NULL,
    operation        text NOT NULL,
    business_key     text NOT NULL,
    params           jsonb NOT NULL,
    params_digest    text NOT NULL,
    resource_version text,
    environment      text NOT NULL,
    -- W3C traceparent，执行器据此接上发起方的链路。
    trace_parent     text,
    state            text NOT NULL CHECK (state IN (
        'pending_approval', 'approved', 'dispatching', 'unknown',
        'succeeded', 'failed', 'manual', 'rejected', 'expired', 'cancelled')),
    lease_epoch      bigint NOT NULL DEFAULT 0,
    lease_owner      text,
    lease_until      timestamptz,
    available_at     timestamptz NOT NULL DEFAULT clock_timestamp(),
    attempts         integer NOT NULL DEFAULT 0,
    receipt          jsonb,
    error            jsonb,
    created_at       timestamptz NOT NULL DEFAULT clock_timestamp(),
    updated_at       timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (tenant_id, action_id),
    FOREIGN KEY (tenant_id, instance_id) REFERENCES agentweft.app_instances,
    FOREIGN KEY (operation, environment) REFERENCES agentweft.connectors,
    CONSTRAINT success_has_receipt CHECK (state <> 'succeeded' OR receipt IS NOT NULL)
);
-- 同一业务意图同时只能有一个有效或已成功的动作。不含应用编号，
-- 因此 Dify 与代码版并行期间也不会各写一次。
CREATE UNIQUE INDEX actions_one_live_intent
    ON agentweft.actions (tenant_id, operation, business_key)
    WHERE state NOT IN ('failed', 'rejected', 'expired', 'cancelled');
-- 流程重放时，同一任务内的同一意图始终得到同一个动作，即使它已被拒绝。
CREATE UNIQUE INDEX actions_one_per_run
    ON agentweft.actions (tenant_id, run_id, operation, business_key) WHERE run_id IS NOT NULL;
CREATE INDEX actions_ready ON agentweft.actions (operation, available_at)
    WHERE state IN ('approved', 'dispatching', 'unknown');
CREATE INDEX actions_manual ON agentweft.actions (created_at) WHERE state = 'manual';

-- 审批。一个动作最多一条，参数摘要与动作绑定。
CREATE TABLE agentweft.approvals (
    tenant_id     text NOT NULL,
    approval_id   uuid NOT NULL DEFAULT gen_random_uuid(),
    action_id     uuid NOT NULL,
    role          text NOT NULL,
    allow_self    boolean NOT NULL,
    params_digest text NOT NULL,
    state         text NOT NULL DEFAULT 'pending'
        CHECK (state IN ('pending', 'approved', 'rejected', 'expired', 'cancelled')),
    expires_at    timestamptz NOT NULL,
    decided_by    text,
    decided_at    timestamptz,
    PRIMARY KEY (tenant_id, approval_id),
    UNIQUE (tenant_id, action_id),
    FOREIGN KEY (tenant_id, action_id) REFERENCES agentweft.actions
);
CREATE INDEX approvals_pending ON agentweft.approvals (expires_at) WHERE state = 'pending';

-- 动作审计，只追加。与动作状态在同一事务写入，写不进去则状态变化一并回滚。
CREATE TABLE agentweft.action_events (
    event_id   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id  text NOT NULL,
    action_id  uuid NOT NULL,
    kind       text NOT NULL,
    actor      text NOT NULL,
    detail     jsonb NOT NULL DEFAULT '{}',
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    FOREIGN KEY (tenant_id, action_id) REFERENCES agentweft.actions
);
CREATE INDEX action_events_by_action ON agentweft.action_events (tenant_id, action_id, event_id);

-- 任务当前的等待条件。wait_id 使用 LangGraph 的中断编号，恢复时按编号分别传值。
CREATE TABLE agentweft.run_waits (
    tenant_id   text NOT NULL,
    run_id      uuid NOT NULL,
    wait_id     text NOT NULL,
    kind        text NOT NULL CHECK (kind IN ('action', 'timer', 'input')),
    action_id   uuid,
    due_at      timestamptz,
    detail      jsonb NOT NULL DEFAULT '{}',
    resolved_at timestamptz,
    value       jsonb,
    PRIMARY KEY (tenant_id, run_id, wait_id),
    FOREIGN KEY (tenant_id, run_id) REFERENCES agentweft.runs ON DELETE CASCADE,
    CONSTRAINT wait_has_condition CHECK (
        (kind = 'action') = (action_id IS NOT NULL) AND (kind = 'timer') = (due_at IS NOT NULL))
);
CREATE INDEX run_waits_action ON agentweft.run_waits (tenant_id, action_id)
    WHERE kind = 'action' AND resolved_at IS NULL;
CREATE INDEX run_waits_timer ON agentweft.run_waits (due_at)
    WHERE kind = 'timer' AND resolved_at IS NULL;

-- 会话状态，用版本号防止并发覆盖。
CREATE TABLE agentweft.sessions (
    tenant_id   text NOT NULL,
    instance_id text NOT NULL,
    session_id  uuid NOT NULL,
    subject_id  text NOT NULL,
    version     bigint NOT NULL,
    state       jsonb NOT NULL,
    updated_at  timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (tenant_id, instance_id, session_id),
    FOREIGN KEY (tenant_id, instance_id) REFERENCES agentweft.app_instances
);

-- 用户 Skill。每次保存产生不可变版本，启用与停用只改 skills 一行。
CREATE TABLE agentweft.skills (
    tenant_id       text NOT NULL,
    instance_id     text NOT NULL,
    owner_id        text NOT NULL,
    name            text NOT NULL,
    generation      bigint NOT NULL DEFAULT 1,
    active_revision integer,
    PRIMARY KEY (tenant_id, instance_id, owner_id, name),
    FOREIGN KEY (tenant_id, instance_id) REFERENCES agentweft.app_instances
);
CREATE TABLE agentweft.skill_revisions (
    tenant_id   text NOT NULL,
    instance_id text NOT NULL,
    owner_id    text NOT NULL,
    name        text NOT NULL,
    revision    integer NOT NULL CHECK (revision > 0),
    document    text NOT NULL CHECK (octet_length(document) <= 32768),
    digest      text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (tenant_id, instance_id, owner_id, name, revision),
    FOREIGN KEY (tenant_id, instance_id, owner_id, name) REFERENCES agentweft.skills
);
ALTER TABLE agentweft.skills ADD CONSTRAINT active_revision_exists
    FOREIGN KEY (tenant_id, instance_id, owner_id, name, active_revision)
    REFERENCES agentweft.skill_revisions;

-- 用户对一次回答的反馈，用于发现问题并补充评测数据集。不保存问题与回答正文。
CREATE TABLE agentweft.feedback (
    tenant_id   text NOT NULL,
    feedback_id uuid NOT NULL DEFAULT gen_random_uuid(),
    instance_id text NOT NULL,
    subject_id  text NOT NULL,
    trace_id    text NOT NULL,
    rating      smallint NOT NULL CHECK (rating IN (-1, 1)),
    reason      text NOT NULL DEFAULT '' CHECK (length(reason) <= 2000),
    created_at  timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (tenant_id, feedback_id),
    UNIQUE (tenant_id, trace_id, subject_id),
    FOREIGN KEY (tenant_id, instance_id) REFERENCES agentweft.app_instances
);

-- 租户隔离的第二道防线：即使接口代码漏写租户条件，也读不到其他租户的数据。
-- Worker 与执行器跨租户领取任务，读取不受限，写入仍只能走函数。
DO $$
DECLARE table_name text;
BEGIN
    FOREACH table_name IN ARRAY ARRAY[
        'runs', 'run_events', 'actions', 'approvals',
        'action_events', 'run_waits', 'sessions', 'skills', 'skill_revisions',
        'feedback'] LOOP
        EXECUTE format('ALTER TABLE agentweft.%I ENABLE ROW LEVEL SECURITY', table_name);
        EXECUTE format(
            'CREATE POLICY api_tenant ON agentweft.%I FOR SELECT TO aw_api '
            'USING (tenant_id = current_setting(''agentweft.tenant_id'', true))', table_name);
        EXECUTE format(
            'CREATE POLICY background ON agentweft.%I FOR SELECT TO aw_worker, aw_executor '
            'USING (true)', table_name);
    END LOOP;
END $$;

ALTER TABLE agentweft.app_instances ENABLE ROW LEVEL SECURITY;
ALTER TABLE agentweft.switches ENABLE ROW LEVEL SECURITY;
CREATE POLICY directory ON agentweft.app_instances FOR SELECT
    TO aw_api, aw_worker, aw_executor USING (true);
CREATE POLICY directory ON agentweft.switches FOR SELECT
    TO aw_api, aw_worker, aw_executor USING (true);

GRANT USAGE ON SCHEMA agentweft TO aw_api, aw_worker, aw_executor, aw_admin;
GRANT SELECT ON ALL TABLES IN SCHEMA agentweft TO aw_api, aw_worker, aw_executor;

-- 控制面角色：发布、实例配置、连接器与停用开关。看不到任务、动作和会话内容。
CREATE POLICY control ON agentweft.app_instances FOR ALL TO aw_admin USING (true);
CREATE POLICY control ON agentweft.switches FOR ALL TO aw_admin USING (true);
GRANT SELECT, INSERT ON agentweft.releases TO aw_admin;
GRANT SELECT, INSERT, UPDATE ON agentweft.app_instances, agentweft.connectors TO aw_admin;
GRANT SELECT, INSERT, DELETE ON agentweft.switches TO aw_admin;
