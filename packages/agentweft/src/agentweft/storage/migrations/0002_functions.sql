-- AgentWeft 状态迁移函数。全部以表所有者身份执行，运行角色只能调用，不能绕过检查。
--
-- 自定义错误码
--   AW001 租约失效          AW002 同一请求键的输入不同  AW003 版本已变化
--   AW004 排队已满          AW005 应用或动作已停用      AW006 审批已经结束
--   AW007 任务已请求取消    AW008 审批的内容已变化      AW009 不能审批自己的动作
--   AW010 同一业务键的参数不同，错误说明为写动作名称
--
-- 函数均为 VOLATILE：在读已提交级别下，每条语句都能看到此前已提交的变化。
-- 唤醒逻辑依赖这一点，不得改为 STABLE，也不得把加锁与条件更新合并成一条语句。

-- 锁定任务行并核对租约。写检查点与登记动作前必须在同一事务中调用。
-- 使用共享锁，因此同一执行者的并行分支不会互相阻塞；同一事务内不得再升级为更新锁。
CREATE FUNCTION agentweft.hold_lease(p_tenant text, p_run uuid, p_epoch bigint)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
BEGIN
    PERFORM 1 FROM runs
     WHERE tenant_id = p_tenant AND run_id = p_run AND state = 'running'
       AND lease_epoch = p_epoch AND lease_until > clock_timestamp()
       FOR SHARE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'lease_lost' USING ERRCODE = 'AW001';
    END IF;
END $$;

-- 保存检查点前调用：核对租约，并清零接管次数。
-- 任务有了新进展，说明此前的进程退出不是它造成的，不应与同进程的问题任务一起被判失败。
CREATE FUNCTION agentweft.mark_progress(p_tenant text, p_run uuid, p_epoch bigint)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
BEGIN
    UPDATE runs SET takeovers = 0
     WHERE tenant_id = p_tenant AND run_id = p_run AND lease_epoch = p_epoch AND takeovers > 0;
    PERFORM hold_lease(p_tenant, p_run, p_epoch);
END $$;

-- 以更新锁核对租约，供会修改任务行的函数内部使用。返回用户是否已请求取消。
CREATE FUNCTION agentweft.lock_lease(p_tenant text, p_run uuid, p_epoch bigint)
RETURNS boolean LANGUAGE plpgsql SET search_path = agentweft, pg_temp AS $$
DECLARE v_cancelled boolean;
BEGIN
    SELECT cancel_requested_at IS NOT NULL INTO v_cancelled FROM runs
     WHERE tenant_id = p_tenant AND run_id = p_run AND state = 'running'
       AND lease_epoch = p_epoch AND lease_until > clock_timestamp()
       FOR UPDATE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'lease_lost' USING ERRCODE = 'AW001';
    END IF;
    RETURN v_cancelled;
END $$;

-- 追加一条状态变化事件。调用方必须已持有任务行的更新锁，序号才能连续。
CREATE FUNCTION agentweft.write_event(p_tenant text, p_run uuid, p_kind text, p_payload jsonb)
RETURNS bigint LANGUAGE plpgsql SET search_path = agentweft, pg_temp AS $$
DECLARE v_seq bigint;
BEGIN
    UPDATE runs SET last_seq = last_seq + 1
     WHERE tenant_id = p_tenant AND run_id = p_run RETURNING last_seq INTO v_seq;
    INSERT INTO run_events (tenant_id, run_id, seq, kind, payload)
    VALUES (p_tenant, p_run, v_seq, p_kind, p_payload);
    RETURN v_seq;
END $$;

-- 写入终态：释放执行权，清理未满足的等待，终态事件一定是最后一条。
-- 所有任务都从这里结束。调用方必须已持有任务行的更新锁。
CREATE FUNCTION agentweft.end_run(
    p_tenant text, p_run uuid, p_state text, p_output jsonb DEFAULT NULL,
    p_error jsonb DEFAULT NULL, p_carried jsonb DEFAULT NULL)
RETURNS void LANGUAGE plpgsql SET search_path = agentweft, pg_temp AS $$
BEGIN
    UPDATE runs SET state = p_state, output = p_output, error = p_error, lease_owner = NULL,
           lease_until = NULL, finished_at = clock_timestamp(),
           carried = coalesce(p_carried, carried)
     WHERE tenant_id = p_tenant AND run_id = p_run;
    DELETE FROM run_waits
     WHERE tenant_id = p_tenant AND run_id = p_run AND resolved_at IS NULL;
    PERFORM write_event(p_tenant, p_run, 'run.' || p_state, coalesce(p_error, '{}'));
    -- 通知只用于减少轮询延迟，丢失时接口仍会按固定间隔查询。
    PERFORM pg_notify('agentweft_events', p_run::text);
END $$;

-- 受理任务。相同请求键且内容一致时返回原任务。
CREATE FUNCTION agentweft.accept_run(
    p_tenant text, p_instance text, p_subject text, p_auth_ref text,
    p_request_key text, p_input jsonb, p_digest text, p_parent uuid DEFAULT NULL,
    p_trace text DEFAULT NULL)
RETURNS TABLE (run_id uuid, created boolean)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
#variable_conflict use_column
DECLARE v_instance app_instances; v_run runs;
BEGIN
    SELECT * INTO v_run FROM runs r WHERE r.tenant_id = p_tenant AND r.instance_id = p_instance
       AND r.subject_id = p_subject AND r.request_key = p_request_key;
    IF NOT FOUND THEN
        SELECT * INTO v_instance FROM app_instances i
         WHERE i.tenant_id = p_tenant AND i.instance_id = p_instance;
        IF NOT FOUND OR NOT v_instance.enabled THEN
            RAISE EXCEPTION 'disabled' USING ERRCODE = 'AW005';
        END IF;
        IF (SELECT count(*) FROM (SELECT 1 FROM runs r WHERE r.tenant_id = p_tenant
              AND r.instance_id = p_instance AND r.state = 'queued'
              LIMIT v_instance.max_queued) q) >= v_instance.max_queued THEN
            RAISE EXCEPTION 'overloaded' USING ERRCODE = 'AW004';
        END IF;
        INSERT INTO runs AS r (tenant_id, instance_id, release_id, config_version, subject_id,
                          auth_ref, parent_run_id, request_key, input, input_digest,
                          trace_parent)
        VALUES (p_tenant, p_instance, v_instance.release_id, v_instance.config_version, p_subject,
                p_auth_ref, p_parent, p_request_key, p_input, p_digest, p_trace)
        ON CONFLICT (tenant_id, instance_id, subject_id, request_key) DO NOTHING
        RETURNING r.* INTO v_run;
        IF FOUND THEN
            PERFORM write_event(p_tenant, v_run.run_id, 'run.accepted', '{}');
            RETURN QUERY SELECT v_run.run_id, true;
            RETURN;
        END IF;
        -- 并发请求抢先插入，取它的结果继续核对。
        SELECT * INTO STRICT v_run FROM runs r
         WHERE r.tenant_id = p_tenant AND r.instance_id = p_instance
           AND r.subject_id = p_subject AND r.request_key = p_request_key;
    END IF;
    IF v_run.input_digest <> p_digest THEN
        RAISE EXCEPTION 'request_key_conflict' USING ERRCODE = 'AW002';
    END IF;
    RETURN QUERY SELECT v_run.run_id, false;
END $$;

-- 领取一个任务。优先接管租约过期的任务，其次按实例占用比例公平领取排队任务。
-- 没有可领取的任务时返回空集。p_claim 是本次领取的编号；p_repeated 表示同一编号的上一次领取
-- 没有收到应答，若它其实已经领到，则续租并返回同一个任务。
CREATE FUNCTION agentweft.claim_run(
    p_claim text, p_releases text[], p_lease interval, p_repeated boolean DEFAULT false,
    p_max_takeovers integer DEFAULT 5)
RETURNS TABLE (tenant_id text, run_id uuid, lease_epoch bigint)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
#variable_conflict use_column
DECLARE v_group record; v_run runs;
BEGIN
    IF p_repeated THEN
        RETURN QUERY UPDATE runs r SET lease_until = clock_timestamp() + p_lease
         WHERE r.state = 'running' AND r.lease_owner = p_claim
         RETURNING r.tenant_id, r.run_id, r.lease_epoch;
        IF FOUND THEN
            RETURN;
        END IF;
    END IF;
    -- 过期任务已经占用名额，接管不需要重新核对并发上限。已请求取消或反复崩溃的不再执行。
    LOOP
        SELECT * INTO v_run FROM runs r
         WHERE r.state = 'running' AND r.lease_until <= clock_timestamp()
           AND r.release_id = ANY (p_releases)
         ORDER BY r.lease_until LIMIT 1 FOR UPDATE SKIP LOCKED;
        EXIT WHEN NOT FOUND;
        IF v_run.cancel_requested_at IS NOT NULL THEN
            PERFORM end_run(v_run.tenant_id, v_run.run_id, 'cancelled');
        ELSIF v_run.takeovers >= p_max_takeovers THEN
            PERFORM end_run(v_run.tenant_id, v_run.run_id, 'failed', NULL,
                '{"code": "worker_crashed", "message": "执行进程多次异常退出，任务没有写回结果"}');
        ELSE
            EXIT;
        END IF;
    END LOOP;
    IF v_run.run_id IS NULL THEN
        FOR v_group IN
            SELECT i.tenant_id, i.instance_id, i.max_running
              FROM app_instances i
             WHERE i.enabled AND EXISTS (
                   SELECT 1 FROM runs r WHERE r.tenant_id = i.tenant_id
                      AND r.instance_id = i.instance_id AND r.state = 'queued'
                      AND r.available_at <= clock_timestamp() AND r.release_id = ANY (p_releases))
             ORDER BY (SELECT count(*) FROM runs r WHERE r.tenant_id = i.tenant_id
                         AND r.instance_id = i.instance_id AND r.state = 'running')::float8
                      / i.max_running, random()
        LOOP
            -- 同一实例的领取串行化，加锁后重新计数，保证不会超过上限。
            CONTINUE WHEN NOT pg_try_advisory_xact_lock(
                hashtextextended(v_group.tenant_id || '/' || v_group.instance_id, 0));
            CONTINUE WHEN (SELECT count(*) FROM runs r WHERE r.tenant_id = v_group.tenant_id
                AND r.instance_id = v_group.instance_id AND r.state = 'running')
                >= v_group.max_running;
            SELECT * INTO v_run FROM runs r
             WHERE r.tenant_id = v_group.tenant_id AND r.instance_id = v_group.instance_id
               AND r.state = 'queued' AND r.available_at <= clock_timestamp()
               AND r.release_id = ANY (p_releases)
             ORDER BY r.available_at LIMIT 1 FOR UPDATE SKIP LOCKED;
            EXIT WHEN FOUND;
        END LOOP;
        IF v_run.run_id IS NULL THEN
            RETURN;
        END IF;
    END IF;
    UPDATE runs r SET state = 'running', lease_epoch = r.lease_epoch + 1, lease_owner = p_claim,
           lease_until = clock_timestamp() + p_lease,
           takeovers = r.takeovers + (v_run.state = 'running')::integer
     WHERE r.tenant_id = v_run.tenant_id AND r.run_id = v_run.run_id
     RETURNING r.* INTO v_run;
    PERFORM write_event(v_run.tenant_id, v_run.run_id, 'run.started',
                        jsonb_build_object('epoch', v_run.lease_epoch));
    RETURN QUERY SELECT v_run.tenant_id, v_run.run_id, v_run.lease_epoch;
END $$;

-- 续租。返回是否已请求取消；租约失效时报错，执行者必须立即停止。
CREATE FUNCTION agentweft.renew_run(
    p_tenant text, p_run uuid, p_epoch bigint, p_lease interval, p_carried jsonb DEFAULT NULL)
RETURNS boolean LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
DECLARE v_cancelled boolean := lock_lease(p_tenant, p_run, p_epoch);
BEGIN
    UPDATE runs SET lease_until = clock_timestamp() + p_lease,
           carried = coalesce(p_carried, carried)
     WHERE tenant_id = p_tenant AND run_id = p_run;
    RETURN v_cancelled;
END $$;

-- 追加一批业务事件。这里不发通知：带通知的事务在提交时全库排队，而追加事件是最频繁的写入，
-- 由调用方提交后另行通知。没有收到应答时用原批次编号重发，已经写入的不会重复。
CREATE FUNCTION agentweft.append_events(
    p_tenant text, p_run uuid, p_epoch bigint, p_batch uuid, p_events jsonb)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
DECLARE v_before bigint;
BEGIN
    PERFORM lock_lease(p_tenant, p_run, p_epoch);
    UPDATE runs SET last_seq = last_seq + jsonb_array_length(p_events), last_batch = p_batch
     WHERE tenant_id = p_tenant AND run_id = p_run AND last_batch IS DISTINCT FROM p_batch
     RETURNING last_seq - jsonb_array_length(p_events) INTO v_before;
    IF NOT FOUND THEN
        RETURN;
    END IF;
    INSERT INTO run_events (tenant_id, run_id, seq, kind, payload)
    SELECT p_tenant, p_run, v_before + e.number, e.event ->> 'kind', e.event -> 'payload'
      FROM jsonb_array_elements(p_events) WITH ORDINALITY AS e (event, number);
END $$;

-- 任务进入等待，返回新状态。p_waits 是当前全部等待条件；若条件在此之前已满足，直接重新排队；
-- 若用户已请求取消，直接结束，因为等待期间没有执行者会去处理取消。
CREATE FUNCTION agentweft.park_run(
    p_tenant text, p_run uuid, p_epoch bigint, p_waits jsonb, p_carried jsonb DEFAULT NULL)
RETURNS text LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
DECLARE v_state text;
BEGIN
    IF jsonb_array_length(p_waits) = 0 THEN
        RAISE EXCEPTION 'park_run requires at least one wait';
    END IF;
    -- 先锁定动作，再锁定任务。动作由其他任务登记时，它的通知看不到这里尚未提交的等待条件；
    -- 锁住之后，要么这里看到它的结果，要么它看到这里的等待。这种锁不妨碍执行器领取。
    PERFORM 1 FROM actions WHERE tenant_id = p_tenant AND action_id IN (
        SELECT (w ->> 'action_id')::uuid FROM jsonb_array_elements(p_waits) w)
     ORDER BY action_id FOR KEY SHARE;
    IF lock_lease(p_tenant, p_run, p_epoch) THEN
        PERFORM end_run(p_tenant, p_run, 'cancelled', p_carried => p_carried);
        RETURN 'cancelled';
    END IF;
    DELETE FROM run_waits WHERE tenant_id = p_tenant AND run_id = p_run
       AND wait_id NOT IN (SELECT w ->> 'wait_id' FROM jsonb_array_elements(p_waits) w);
    INSERT INTO run_waits (tenant_id, run_id, wait_id, kind, action_id, due_at, detail)
    SELECT p_tenant, p_run, w ->> 'wait_id', w ->> 'kind', (w ->> 'action_id')::uuid,
           (w ->> 'due_at')::timestamptz, coalesce(w -> 'detail', '{}')
      FROM jsonb_array_elements(p_waits) w
    ON CONFLICT DO NOTHING;
    -- 动作可能在提案之后、进入等待之前已经完成，这里补上错过的唤醒。
    UPDATE run_waits w SET resolved_at = clock_timestamp(),
           value = jsonb_build_object('state', a.state)
      FROM actions a
     WHERE w.tenant_id = p_tenant AND w.run_id = p_run AND w.resolved_at IS NULL
       AND a.tenant_id = w.tenant_id AND a.action_id = w.action_id
       AND a.state IN ('succeeded', 'failed', 'rejected', 'expired', 'cancelled');
    v_state := CASE WHEN EXISTS (SELECT 1 FROM run_waits WHERE tenant_id = p_tenant
                 AND run_id = p_run AND resolved_at IS NOT NULL) THEN 'queued' ELSE 'waiting' END;
    UPDATE runs SET state = v_state, lease_owner = NULL, lease_until = NULL, takeovers = 0,
           available_at = clock_timestamp(), carried = coalesce(p_carried, carried)
     WHERE tenant_id = p_tenant AND run_id = p_run;
    PERFORM write_event(p_tenant, p_run, 'run.waiting', jsonb_build_object('waits', (
        SELECT jsonb_agg(jsonb_build_object('wait_id', w -> 'wait_id', 'kind', w -> 'kind'))
          FROM jsonb_array_elements(p_waits) w)));
    PERFORM pg_notify('agentweft_events', p_run::text);
    RETURN v_state;
END $$;

-- 放弃本次执行，延迟后重新排队；已请求取消时直接结束。用于可重试的失败与进程正常退出。
CREATE FUNCTION agentweft.requeue_run(
    p_tenant text, p_run uuid, p_epoch bigint, p_delay interval, p_carried jsonb DEFAULT NULL)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
BEGIN
    IF lock_lease(p_tenant, p_run, p_epoch) THEN
        PERFORM end_run(p_tenant, p_run, 'cancelled', p_carried => p_carried);
        RETURN;
    END IF;
    UPDATE runs SET state = 'queued', lease_owner = NULL, lease_until = NULL, takeovers = 0,
           available_at = clock_timestamp() + p_delay, carried = coalesce(p_carried, carried)
     WHERE tenant_id = p_tenant AND run_id = p_run;
END $$;

-- 结束任务。与取消并发时，先锁定任务行的一方生效。
CREATE FUNCTION agentweft.finish_run(
    p_tenant text, p_run uuid, p_epoch bigint, p_state text, p_output jsonb, p_error jsonb,
    p_carried jsonb DEFAULT NULL)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
BEGIN
    IF p_state NOT IN ('succeeded', 'failed', 'cancelled') THEN
        RAISE EXCEPTION 'not a terminal state: %', p_state;
    END IF;
    -- 取消会打断业务代码并引发各种错误，这时的失败就是取消。
    IF lock_lease(p_tenant, p_run, p_epoch) AND p_state = 'failed' THEN
        PERFORM end_run(p_tenant, p_run, 'cancelled', p_carried => p_carried);
    ELSE
        PERFORM end_run(p_tenant, p_run, p_state, p_output, p_error, p_carried);
    END IF;
END $$;

-- 把动作变化告知发起它和等待它的任务：写入事件，到达终态时解除等待。
-- 等待期间没有 Worker 在运行，因此只能在这里写。调用方必须已锁定动作行。
CREATE FUNCTION agentweft.notify_runs(p_tenant text, p_action uuid, p_state text)
RETURNS void LANGUAGE plpgsql SET search_path = agentweft, pg_temp AS $$
DECLARE
    v_run record;
    v_final boolean := p_state IN (
        'succeeded', 'failed', 'rejected', 'expired', 'cancelled');
BEGIN
    -- 逐个按编号加锁。必须先无条件锁定任务行，再判断状态；
    -- 若直接 UPDATE ... WHERE state = 'waiting'，会漏掉正在进入等待的任务。
    FOR v_run IN
        SELECT run_id, finished_at IS NOT NULL AS finished
          FROM runs WHERE tenant_id = p_tenant AND run_id IN (
            SELECT a.run_id FROM actions a WHERE a.tenant_id = p_tenant AND a.action_id = p_action
            UNION SELECT w.run_id FROM run_waits w
             WHERE w.tenant_id = p_tenant AND w.action_id = p_action
               AND w.kind = 'action' AND w.resolved_at IS NULL)
         ORDER BY run_id FOR UPDATE
    LOOP
        -- 终态事件必须是最后一条，不再向已结束的任务追加。
        CONTINUE WHEN v_run.finished;
        PERFORM write_event(p_tenant, v_run.run_id, 'action.updated',
            jsonb_build_object('action_id', p_action, 'state', p_state));
        PERFORM pg_notify('agentweft_events', v_run.run_id::text);
        CONTINUE WHEN NOT v_final;
        UPDATE run_waits SET resolved_at = clock_timestamp(),
               value = jsonb_build_object('state', p_state)
         WHERE tenant_id = p_tenant AND run_id = v_run.run_id AND action_id = p_action
           AND resolved_at IS NULL;
        IF FOUND THEN
            UPDATE runs SET state = 'queued', available_at = clock_timestamp()
             WHERE tenant_id = p_tenant AND run_id = v_run.run_id AND state = 'waiting';
        END IF;
    END LOOP;
END $$;

-- 唤醒定时器到期的任务，返回唤醒数量。Worker 周期调用。
CREATE FUNCTION agentweft.wake_due_timers(p_limit integer)
RETURNS integer LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
DECLARE v_run record; v_count integer := 0;
BEGIN
    FOR v_run IN
        -- 先排除不在等待的任务再限制数量，否则它们会一直占满名额，使其他任务永远不被唤醒。
        SELECT r.tenant_id, r.run_id FROM runs r
         WHERE r.state = 'waiting' AND (r.tenant_id, r.run_id) IN (
               SELECT w.tenant_id, w.run_id FROM run_waits w JOIN runs x USING (tenant_id, run_id)
                WHERE w.kind = 'timer' AND w.resolved_at IS NULL
                  AND w.due_at <= clock_timestamp() AND x.state = 'waiting'
                ORDER BY w.due_at LIMIT p_limit)
         ORDER BY r.run_id FOR UPDATE SKIP LOCKED
    LOOP
        UPDATE run_waits SET resolved_at = clock_timestamp(), value = '{}'
         WHERE tenant_id = v_run.tenant_id AND run_id = v_run.run_id AND kind = 'timer'
           AND resolved_at IS NULL AND due_at <= clock_timestamp();
        UPDATE runs SET state = 'queued', available_at = clock_timestamp()
         WHERE tenant_id = v_run.tenant_id AND run_id = v_run.run_id;
        v_count := v_count + 1;
    END LOOP;
    RETURN v_count;
END $$;

-- 提交用户输入。提交人资格与内容格式由接口在调用前校验。
CREATE FUNCTION agentweft.submit_input(p_tenant text, p_run uuid, p_wait text, p_value jsonb)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
BEGIN
    PERFORM 1 FROM runs WHERE tenant_id = p_tenant AND run_id = p_run FOR UPDATE;
    UPDATE run_waits SET resolved_at = clock_timestamp(), value = p_value
     WHERE tenant_id = p_tenant AND run_id = p_run AND wait_id = p_wait AND kind = 'input'
       AND resolved_at IS NULL;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'input_not_expected' USING ERRCODE = 'AW003';
    END IF;
    UPDATE runs SET state = 'queued', available_at = clock_timestamp()
     WHERE tenant_id = p_tenant AND run_id = p_run AND state = 'waiting';
END $$;

-- 修改动作状态并写审计。所有动作状态变化都经过这里。
CREATE FUNCTION agentweft.move_action(
    p_tenant text, p_action uuid, p_state text, p_actor text, p_detail jsonb)
RETURNS void LANGUAGE plpgsql SET search_path = agentweft, pg_temp AS $$
BEGIN
    UPDATE actions SET state = p_state, updated_at = clock_timestamp(),
           lease_owner = NULL, lease_until = NULL
     WHERE tenant_id = p_tenant AND action_id = p_action;
    INSERT INTO action_events (tenant_id, action_id, kind, actor, detail)
    VALUES (p_tenant, p_action, p_state, p_actor, p_detail);
    PERFORM notify_runs(p_tenant, p_action, p_state);
END $$;

-- 任务是否提出过这个动作：首次登记，或以相同内容加入了已有的动作。
CREATE FUNCTION agentweft.has_proposed(p_tenant text, p_action uuid, p_run uuid)
RETURNS boolean LANGUAGE sql SET search_path = agentweft, pg_temp AS $$
    SELECT EXISTS (SELECT 1 FROM action_events WHERE tenant_id = p_tenant AND action_id = p_action
                    AND kind IN ('proposed', 'joined') AND detail ->> 'run_id' = p_run::text)
$$;

-- 登记写动作提案。p_run 为 NULL 时由工具网关发起，不核对租约。
-- p_approval 为 NULL 表示免审批，否则包含 role、ttl_s、allow_self。
CREATE FUNCTION agentweft.propose_action(
    p_tenant text, p_run uuid, p_epoch bigint, p_instance text, p_subject text, p_auth_ref text,
    p_operation text, p_environment text, p_business_key text, p_params jsonb, p_digest text,
    p_resource_version text, p_approval jsonb, p_trace text DEFAULT NULL)
RETURNS TABLE (action_id uuid, state text, created boolean)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
#variable_conflict use_column
DECLARE v_action actions; v_state text;
BEGIN
    IF p_run IS NOT NULL THEN
        PERFORM hold_lease(p_tenant, p_run, p_epoch);
    END IF;
    IF EXISTS (SELECT 1 FROM switches s WHERE s.tenant_id = p_tenant
                AND s.kind = 'operation' AND s.name = p_operation) THEN
        RAISE EXCEPTION 'disabled' USING ERRCODE = 'AW005';
    END IF;
    v_state := CASE WHEN p_approval IS NULL THEN 'approved' ELSE 'pending_approval' END;
    LOOP
        -- 先找本任务提出过的动作，即使它已经失败；再找其他来源的有效动作。
        SELECT a.* INTO v_action FROM actions a
         CROSS JOIN LATERAL (SELECT has_proposed(p_tenant, a.action_id, p_run) AS own) p
         WHERE a.tenant_id = p_tenant AND a.operation = p_operation
           AND a.business_key = p_business_key
           AND (p.own OR a.state NOT IN ('failed', 'rejected', 'expired', 'cancelled'))
         ORDER BY p.own DESC LIMIT 1;
        EXIT WHEN FOUND;
        -- 重放可以取回已登记的动作，但用户请求取消之后不能再产生新的写入。
        IF EXISTS (SELECT 1 FROM runs r WHERE r.tenant_id = p_tenant AND r.run_id = p_run
                    AND r.cancel_requested_at IS NOT NULL) THEN
            RAISE EXCEPTION 'run_cancelled' USING ERRCODE = 'AW007';
        END IF;
        INSERT INTO actions AS a (tenant_id, run_id, instance_id, subject_id, auth_ref, operation,
                    environment, business_key, params, params_digest, resource_version, state,
                    trace_parent)
        VALUES (p_tenant, p_run, p_instance, p_subject, p_auth_ref, p_operation, p_environment,
                p_business_key, p_params, p_digest, p_resource_version, v_state, p_trace)
        ON CONFLICT DO NOTHING RETURNING a.* INTO v_action;
        IF FOUND THEN
            INSERT INTO action_events (tenant_id, action_id, kind, actor, detail)
            VALUES (p_tenant, v_action.action_id, 'proposed', p_subject,
                    jsonb_build_object('run_id', p_run, 'digest', p_digest,
                                       'approval', p_approval));
            IF p_approval IS NOT NULL THEN
                INSERT INTO approvals (tenant_id, action_id, role, allow_self, params_digest,
                                       expires_at)
                VALUES (p_tenant, v_action.action_id, p_approval ->> 'role',
                        coalesce((p_approval ->> 'allow_self')::boolean, false), p_digest,
                        clock_timestamp() + make_interval(secs => (p_approval ->> 'ttl_s')::float8));
            END IF;
            RETURN QUERY SELECT v_action.action_id, v_action.state, true;
            RETURN;
        END IF;
        -- 插入冲突但随后又查不到，说明对方刚好结束，重新判断即可。
    END LOOP;
    IF v_action.params_digest <> p_digest THEN
        RAISE EXCEPTION '%', p_operation USING ERRCODE = 'AW010';
    END IF;
    -- 记录还有谁提出过同一意图：审计可查，也是他查看这个动作、读取回执与重放的依据。
    INSERT INTO action_events (tenant_id, action_id, kind, actor, detail)
    SELECT p_tenant, v_action.action_id, 'joined', p_subject, jsonb_build_object('run_id', p_run)
     WHERE NOT EXISTS (SELECT 1 FROM action_events e WHERE e.tenant_id = p_tenant
             AND e.action_id = v_action.action_id AND e.kind IN ('proposed', 'joined')
             AND e.actor = p_subject
             AND e.detail ->> 'run_id' IS NOT DISTINCT FROM p_run::text);
    RETURN QUERY SELECT v_action.action_id, v_action.state, false;
END $$;

-- 审批决定。审批角色由接口在调用前核对。
CREATE FUNCTION agentweft.decide_approval(
    p_tenant text, p_approval uuid, p_subject text, p_approve boolean, p_digest text)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
DECLARE v_action actions; v_approval approvals;
BEGIN
    SELECT a.* INTO v_action FROM actions a JOIN approvals p USING (tenant_id, action_id)
     WHERE p.tenant_id = p_tenant AND p.approval_id = p_approval FOR UPDATE OF a;
    SELECT * INTO v_approval FROM approvals
     WHERE tenant_id = p_tenant AND approval_id = p_approval FOR UPDATE;
    IF v_approval.state IS DISTINCT FROM 'pending' OR v_action.state <> 'pending_approval'
       OR v_approval.expires_at <= clock_timestamp() THEN
        RAISE EXCEPTION 'approval_closed' USING ERRCODE = 'AW006';
    END IF;
    IF v_approval.params_digest <> p_digest THEN
        RAISE EXCEPTION 'content_changed' USING ERRCODE = 'AW008';
    END IF;
    IF v_action.subject_id = p_subject AND NOT v_approval.allow_self THEN
        RAISE EXCEPTION 'self_approval' USING ERRCODE = 'AW009';
    END IF;
    UPDATE approvals SET state = CASE WHEN p_approve THEN 'approved' ELSE 'rejected' END,
           decided_by = p_subject, decided_at = clock_timestamp()
     WHERE tenant_id = p_tenant AND approval_id = p_approval;
    PERFORM move_action(p_tenant, v_action.action_id,
        CASE WHEN p_approve THEN 'approved' ELSE 'rejected' END, p_subject, '{}');
END $$;

-- 周期清理：过期审批，以及执行器失联的动作。失联动作一律视为结果不明，不直接重发。
CREATE FUNCTION agentweft.sweep_actions(p_limit integer)
RETURNS integer LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
DECLARE v_action record; v_count integer := 0;
BEGIN
    FOR v_action IN
        -- 两类分别查找，才能各自使用只含未完成记录的索引，不随历史数据变慢。
        SELECT a.tenant_id, a.action_id, a.state FROM actions a
         WHERE (a.tenant_id, a.action_id) IN (
               (SELECT p.tenant_id, p.action_id FROM approvals p
                 WHERE p.state = 'pending' AND p.expires_at <= clock_timestamp()
                 ORDER BY p.expires_at LIMIT p_limit)
               UNION ALL
               (SELECT d.tenant_id, d.action_id FROM actions d
                 WHERE d.state = 'dispatching' AND d.lease_until <= clock_timestamp()
                 LIMIT p_limit))
           AND (a.state = 'pending_approval'
                OR (a.state = 'dispatching' AND a.lease_until <= clock_timestamp()))
           FOR UPDATE OF a SKIP LOCKED
    LOOP
        IF v_action.state = 'pending_approval' THEN
            UPDATE approvals SET state = 'expired'
             WHERE tenant_id = v_action.tenant_id AND action_id = v_action.action_id
               AND state = 'pending';
            PERFORM move_action(v_action.tenant_id, v_action.action_id, 'expired', 'system', '{}');
        ELSE
            PERFORM move_action(v_action.tenant_id, v_action.action_id, 'unknown', 'system',
                                '{"reason": "executor_lost"}');
        END IF;
        v_count := v_count + 1;
    END LOOP;
    RETURN v_count;
END $$;

-- 领取动作。p_mode 为 dispatch 时领取已批准的动作准备提交，
-- 为 reconcile 时领取结果不明的动作去查询，状态保持不变。p_claim 与 p_repeated 的含义同 claim_run：
-- 没有收到应答的领取一定没有发出请求，因此取回后可以照常提交，不算结果不明。
CREATE FUNCTION agentweft.claim_action(
    p_claim text, p_mode text, p_operations text[], p_environment text, p_lease interval,
    p_repeated boolean DEFAULT false)
RETURNS TABLE (tenant_id text, action_id uuid, lease_epoch bigint)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
#variable_conflict use_column
DECLARE v_action actions;
BEGIN
    IF p_repeated THEN
        RETURN QUERY UPDATE actions a SET lease_until = clock_timestamp() + p_lease
         WHERE a.state = CASE p_mode WHEN 'dispatch' THEN 'dispatching'
                                     WHEN 'reconcile' THEN 'unknown' END
           AND a.operation = ANY (p_operations) AND a.lease_owner = p_claim
         RETURNING a.tenant_id, a.action_id, a.lease_epoch;
        IF FOUND THEN
            RETURN;
        END IF;
    END IF;
    SELECT a.* INTO v_action FROM actions a
     WHERE a.state = CASE p_mode WHEN 'dispatch' THEN 'approved' WHEN 'reconcile' THEN 'unknown' END
       AND a.operation = ANY (p_operations) AND a.environment = p_environment
       AND a.available_at <= clock_timestamp()
       AND (a.lease_until IS NULL OR a.lease_until <= clock_timestamp())
       -- 停用只阻止新的提交，不阻止对已提交动作的核对。
       AND (p_mode = 'reconcile' OR NOT EXISTS (SELECT 1 FROM switches s
             WHERE s.tenant_id = a.tenant_id AND s.kind = 'operation' AND s.name = a.operation))
       -- 使用较弱的锁，才不会跳过任务正要等待的动作，见 park_run。
     ORDER BY a.available_at LIMIT 1 FOR NO KEY UPDATE SKIP LOCKED;
    IF NOT FOUND THEN
        RETURN;
    END IF;
    UPDATE actions a SET lease_epoch = a.lease_epoch + 1, lease_owner = p_claim,
           lease_until = clock_timestamp() + p_lease, updated_at = clock_timestamp(),
           state = CASE p_mode WHEN 'dispatch' THEN 'dispatching' ELSE a.state END,
           attempts = a.attempts + (p_mode = 'dispatch')::integer
     WHERE a.tenant_id = v_action.tenant_id AND a.action_id = v_action.action_id
     RETURNING a.* INTO v_action;
    INSERT INTO action_events (tenant_id, action_id, kind, actor, detail)
    VALUES (v_action.tenant_id, v_action.action_id, p_mode, p_claim,
            jsonb_build_object('epoch', v_action.lease_epoch, 'attempt', v_action.attempts));
    RETURN QUERY SELECT v_action.tenant_id, v_action.action_id, v_action.lease_epoch;
END $$;

-- 写回执行或对账结果，返回结果是否被采用。p_outcome：succeeded、failed、unknown、manual，
-- resubmit（对账确认未生效，允许重新提交），deferred（请求没有发出，稍后再领取）。
CREATE FUNCTION agentweft.settle_action(
    p_tenant text, p_action uuid, p_epoch bigint, p_executor text, p_outcome text,
    p_receipt jsonb, p_error jsonb, p_delay interval DEFAULT interval '0')
RETURNS boolean LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
DECLARE v_action actions;
BEGIN
    SELECT * INTO STRICT v_action FROM actions
     WHERE tenant_id = p_tenant AND action_id = p_action FOR UPDATE;
    IF v_action.lease_epoch <> p_epoch OR v_action.state NOT IN ('dispatching', 'unknown') THEN
        -- 失联后迟到的结果不改变状态，但作为证据保留，由对账采用。
        INSERT INTO action_events (tenant_id, action_id, kind, actor, detail)
        VALUES (p_tenant, p_action, 'late_result', p_executor, jsonb_build_object(
            'epoch', p_epoch, 'outcome', p_outcome, 'receipt', p_receipt, 'error', p_error));
        RETURN false;
    END IF;
    IF p_outcome NOT IN
       ('succeeded', 'failed', 'unknown', 'manual', 'resubmit', 'deferred') THEN
        RAISE EXCEPTION 'unknown outcome: %', p_outcome;
    END IF;
    -- 尚未确认结果的动作不能直接重新提交，必须先经过对账。
    IF p_outcome = 'resubmit' AND v_action.state <> 'unknown' THEN
        RAISE EXCEPTION 'resubmit requires reconciliation';
    END IF;
    IF p_outcome = 'deferred' AND v_action.state <> 'dispatching' THEN
        RAISE EXCEPTION 'deferred requires dispatching';
    END IF;
    UPDATE actions SET receipt = coalesce(p_receipt, receipt), error = p_error,
           available_at = clock_timestamp() + p_delay,
           attempts = attempts - (p_outcome = 'deferred')::integer
     WHERE tenant_id = p_tenant AND action_id = p_action;
    PERFORM move_action(p_tenant, p_action,
        CASE WHEN p_outcome IN ('resubmit', 'deferred') THEN 'approved' ELSE p_outcome END,
        p_executor,
        jsonb_build_object('outcome', p_outcome, 'epoch', p_epoch));
    RETURN true;
END $$;

-- 人工处理结果不明的动作。必须附上依据。
CREATE FUNCTION agentweft.resolve_manual(
    p_tenant text, p_action uuid, p_subject text, p_succeeded boolean, p_receipt jsonb,
    p_evidence text)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
BEGIN
    IF coalesce(p_evidence, '') = '' THEN
        RAISE EXCEPTION 'evidence required';
    END IF;
    PERFORM 1 FROM actions WHERE tenant_id = p_tenant AND action_id = p_action
        AND state = 'manual' FOR UPDATE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'not_manual' USING ERRCODE = 'AW003';
    END IF;
    UPDATE actions SET receipt = p_receipt WHERE tenant_id = p_tenant AND action_id = p_action;
    PERFORM move_action(p_tenant, p_action,
        CASE WHEN p_succeeded THEN 'succeeded' ELSE 'failed' END, p_subject,
        jsonb_build_object('evidence', p_evidence));
END $$;

-- 取消一个任务提出或正在等待、尚未执行的动作。还有其他来源需要的动作不取消，
-- 除非那些任务也已取消。
CREATE FUNCTION agentweft.cancel_actions(p_tenant text, p_run uuid, p_subject text)
RETURNS void LANGUAGE plpgsql SET search_path = agentweft, pg_temp AS $$
DECLARE v_action uuid;
BEGIN
    FOR v_action IN
        SELECT a.action_id FROM actions a
         WHERE a.tenant_id = p_tenant AND a.state IN ('pending_approval', 'approved')
           AND a.action_id IN (
               SELECT o.action_id FROM actions o WHERE o.tenant_id = p_tenant AND o.run_id = p_run
               UNION SELECT w.action_id FROM run_waits w
                WHERE w.tenant_id = p_tenant AND w.run_id = p_run)
           AND NOT EXISTS (
               SELECT 1 FROM action_events e LEFT JOIN runs r
                   ON r.tenant_id = e.tenant_id AND r.run_id = (e.detail ->> 'run_id')::uuid
                WHERE e.tenant_id = p_tenant AND e.action_id = a.action_id
                  AND e.kind IN ('proposed', 'joined')
                  AND e.detail ->> 'run_id' IS DISTINCT FROM p_run::text
                  AND r.cancel_requested_at IS NULL)
         ORDER BY a.action_id FOR UPDATE OF a
    LOOP
        UPDATE approvals SET state = 'cancelled'
         WHERE tenant_id = p_tenant AND action_id = v_action AND state = 'pending';
        PERFORM move_action(p_tenant, v_action, 'cancelled', p_subject, '{}');
    END LOOP;
END $$;

-- 请求取消任务。未执行的动作一并取消；已发出的动作继续对账。返回任务的当前状态。
CREATE FUNCTION agentweft.cancel_run(p_tenant text, p_run uuid, p_subject text)
RETURNS text LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
DECLARE v_state text;
BEGIN
    PERFORM cancel_actions(p_tenant, p_run, p_subject);
    SELECT state INTO STRICT v_state FROM runs
     WHERE tenant_id = p_tenant AND run_id = p_run FOR UPDATE;
    IF v_state IN ('queued', 'waiting') THEN
        UPDATE runs SET cancel_requested_at = clock_timestamp()
         WHERE tenant_id = p_tenant AND run_id = p_run;
        PERFORM end_run(p_tenant, p_run, 'cancelled');
        v_state := 'cancelled';
    ELSIF v_state = 'running' THEN
        -- 由持有租约的 Worker 结束任务。通知使它立即续租并发现取消，丢失时等到下次续租。
        UPDATE runs SET cancel_requested_at = coalesce(cancel_requested_at, clock_timestamp())
         WHERE tenant_id = p_tenant AND run_id = p_run;
        PERFORM pg_notify('agentweft_events', 'cancel:' || p_run);
    END IF;
    -- 第一次清理之后、锁定任务之前，任务可能又登记了动作，再清理一次；此后的登记会被拒绝。
    -- 这里先锁任务后锁动作，与约定的顺序相反，极少数情况下会死锁，由数据库中止一方后重试。
    PERFORM cancel_actions(p_tenant, p_run, p_subject);
    RETURN v_state;
END $$;

-- 保存会话。p_expected 为读取时的版本，新会话传 0。返回新版本。
CREATE FUNCTION agentweft.save_session(
    p_tenant text, p_instance text, p_session uuid, p_subject text, p_expected bigint, p_state jsonb)
RETURNS bigint LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
DECLARE v_version bigint;
BEGIN
    IF p_expected = 0 THEN
        INSERT INTO sessions (tenant_id, instance_id, session_id, subject_id, version, state)
        VALUES (p_tenant, p_instance, p_session, p_subject, 1, p_state)
        ON CONFLICT DO NOTHING RETURNING version INTO v_version;
    ELSE
        UPDATE sessions SET version = version + 1, state = p_state, updated_at = clock_timestamp()
         WHERE tenant_id = p_tenant AND instance_id = p_instance AND session_id = p_session
           AND subject_id = p_subject AND version = p_expected RETURNING version INTO v_version;
    END IF;
    IF v_version IS NULL THEN
        RAISE EXCEPTION 'session_conflict' USING ERRCODE = 'AW003';
    END IF;
    RETURN v_version;
END $$;

-- 保存一个新的 Skill 版本，不改变启用状态。新建时 p_generation 传 0。返回新版本号。
CREATE FUNCTION agentweft.save_skill(
    p_tenant text, p_instance text, p_owner text, p_name text, p_generation bigint,
    p_document text, p_digest text)
RETURNS integer LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
DECLARE v_revision integer;
BEGIN
    IF p_generation = 0 THEN
        INSERT INTO skills (tenant_id, instance_id, owner_id, name)
        VALUES (p_tenant, p_instance, p_owner, p_name) ON CONFLICT DO NOTHING;
    ELSE
        UPDATE skills SET generation = generation + 1
         WHERE tenant_id = p_tenant AND instance_id = p_instance AND owner_id = p_owner
           AND name = p_name AND generation = p_generation;
    END IF;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'skill_conflict' USING ERRCODE = 'AW003';
    END IF;
    SELECT coalesce(max(revision), 0) + 1 INTO v_revision FROM skill_revisions
     WHERE tenant_id = p_tenant AND instance_id = p_instance AND owner_id = p_owner
       AND name = p_name;
    INSERT INTO skill_revisions (tenant_id, instance_id, owner_id, name, revision, document, digest)
    VALUES (p_tenant, p_instance, p_owner, p_name, v_revision, p_document, p_digest);
    RETURN v_revision;
END $$;

-- 启用指定版本；p_revision 为 NULL 表示停用，指定旧版本即回滚。返回新的代次。
CREATE FUNCTION agentweft.activate_skill(
    p_tenant text, p_instance text, p_owner text, p_name text, p_generation bigint,
    p_revision integer)
RETURNS bigint LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
DECLARE v_generation bigint;
BEGIN
    UPDATE skills SET generation = generation + 1, active_revision = p_revision
     WHERE tenant_id = p_tenant AND instance_id = p_instance AND owner_id = p_owner
       AND name = p_name AND generation = p_generation RETURNING generation INTO v_generation;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'skill_conflict' USING ERRCODE = 'AW003';
    END IF;
    RETURN v_generation;
END $$;

-- 保存用户反馈。同一用户对同一次回答只保留最后一次。
CREATE FUNCTION agentweft.save_feedback(
    p_tenant text, p_instance text, p_subject text, p_trace text, p_rating integer,
    p_reason text)
RETURNS void LANGUAGE sql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
    INSERT INTO feedback (tenant_id, instance_id, subject_id, trace_id, rating, reason)
    VALUES (p_tenant, p_instance, p_subject, p_trace, p_rating, p_reason)
    ON CONFLICT (tenant_id, trace_id, subject_id) DO UPDATE
       SET rating = excluded.rating, reason = excluded.reason,
           created_at = clock_timestamp();
$$;

-- 分批删除结束已久的任务，事件与等待条件一并删除，返回删除数量。写动作账本不删除：
-- 它既是审计依据，也是防止同一业务意图再次写入的依据。
CREATE FUNCTION agentweft.prune_runs(p_keep interval, p_limit integer)
RETURNS integer LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
DECLARE v_count integer;
BEGIN
    DELETE FROM runs WHERE (tenant_id, run_id) IN (
        SELECT tenant_id, run_id FROM runs WHERE finished_at < clock_timestamp() - p_keep
         ORDER BY finished_at LIMIT p_limit FOR UPDATE SKIP LOCKED);
    GET DIAGNOSTICS v_count = ROW_COUNT;
    RETURN v_count;
END $$;

-- 分批删除很久没有使用的会话，返回删除数量。
CREATE FUNCTION agentweft.prune_sessions(p_keep interval, p_limit integer)
RETURNS integer LANGUAGE plpgsql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
DECLARE v_count integer;
BEGIN
    DELETE FROM sessions WHERE (tenant_id, instance_id, session_id) IN (
        SELECT tenant_id, instance_id, session_id FROM sessions
         WHERE updated_at < clock_timestamp() - p_keep LIMIT p_limit FOR UPDATE SKIP LOCKED);
    GET DIAGNOSTICS v_count = ROW_COUNT;
    RETURN v_count;
END $$;

-- 运行健康快照，用于指标与告警。只返回数量与时长，不含租户数据。
CREATE FUNCTION agentweft.health()
RETURNS TABLE (name text, value float8)
LANGUAGE sql SECURITY DEFINER SET search_path = agentweft, pg_temp AS $$
    SELECT 'runs.queued', count(*) FROM runs WHERE state = 'queued'
    UNION ALL SELECT 'runs.running', count(*) FROM runs WHERE state = 'running'
    UNION ALL SELECT 'runs.oldest_queued_s', coalesce(extract(epoch FROM
        clock_timestamp() - min(available_at)), 0) FROM runs
        WHERE state = 'queued' AND available_at <= clock_timestamp()
    UNION ALL SELECT 'actions.unknown', count(*) FROM actions WHERE state = 'unknown'
    UNION ALL SELECT 'actions.oldest_unknown_s', coalesce(extract(epoch FROM
        clock_timestamp() - min(created_at)), 0) FROM actions WHERE state = 'unknown'
    UNION ALL SELECT 'actions.manual', count(*) FROM actions WHERE state = 'manual'
    UNION ALL SELECT 'approvals.pending', count(*) FROM approvals WHERE state = 'pending'
$$;

-- 有新的任务或动作可以领取时发出通知，减少空闲执行者的轮询延迟。通知丢失不影响正确性。
CREATE FUNCTION agentweft.announce_ready()
RETURNS trigger LANGUAGE plpgsql SET search_path = agentweft, pg_temp AS $$
BEGIN
    PERFORM pg_notify('agentweft_ready', TG_TABLE_NAME);
    RETURN NULL;
END $$;
CREATE TRIGGER run_ready AFTER INSERT OR UPDATE OF state ON agentweft.runs
    FOR EACH ROW WHEN (NEW.state = 'queued') EXECUTE FUNCTION agentweft.announce_ready();
CREATE TRIGGER action_ready AFTER INSERT OR UPDATE OF state ON agentweft.actions
    FOR EACH ROW WHEN (NEW.state IN ('approved', 'unknown'))
    EXECUTE FUNCTION agentweft.announce_ready();

-- 权限：先收回默认的公共执行权，再逐个授予。未列出的函数只供内部调用。
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA agentweft FROM PUBLIC;
GRANT EXECUTE ON FUNCTION agentweft.accept_run, agentweft.cancel_run, agentweft.submit_input,
    agentweft.propose_action, agentweft.decide_approval, agentweft.resolve_manual,
    agentweft.save_session, agentweft.save_skill, agentweft.activate_skill,
    agentweft.save_feedback TO aw_api;
GRANT EXECUTE ON FUNCTION agentweft.health TO aw_api, aw_worker, aw_executor, aw_admin;
GRANT EXECUTE ON FUNCTION agentweft.hold_lease, agentweft.mark_progress,
    agentweft.accept_run, agentweft.claim_run,
    agentweft.renew_run, agentweft.append_events, agentweft.park_run, agentweft.requeue_run,
    agentweft.finish_run,
    agentweft.wake_due_timers, agentweft.propose_action, agentweft.save_session TO aw_worker;
GRANT EXECUTE ON FUNCTION agentweft.prune_runs, agentweft.prune_sessions TO aw_admin;
GRANT EXECUTE ON FUNCTION agentweft.claim_action, agentweft.settle_action,
    agentweft.sweep_actions TO aw_executor;
