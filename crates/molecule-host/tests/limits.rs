use std::sync::Arc;
use std::time::Duration;
use wasmtime::component::{Component, Linker};
use wasmtime::{Config, Engine};

use molecule_host::hooks::{ActionSpace, AgentConfig, AgentLimits, HostConfig, RunRequest};
use molecule_host::limits::Limits;
use molecule_host::linker::{RunState, add_to_linker, add_wasi_to_linker};
use molecule_host::process::{CommandSpec, run_command_with_limits};
use molecule_host::registry::Registry;
use molecule_host::run::Host;
use molecule_host::workspace::{Workspace, WorkspaceMode};

#[tokio::test]
async fn test_epoch_deadline_kills_infinite_loop() -> anyhow::Result<()> {
    let wat = r#"
        (component
            (type $run-sig (func (result (result))))
            (core module $m
                (func (export "run") (result i32)
                    (loop (br 0))
                    (i32.const 0)
                )
            )
            (core instance $i (instantiate $m))
            (func $r (type $run-sig)
                (canon lift (core func $i "run"))
            )
            (instance $run_inst (export "run" (func $r)))
            (export "wasi:cli/run@0.2.12" (instance $run_inst))
        )
    "#;
    let bytes = wat::parse_str(wat)?;
    let temp = tempfile::tempdir()?;
    let wasm_path = temp.path().join("infloop.wasm");
    std::fs::write(&wasm_path, bytes)?;

    let registry = Registry::load(temp.path())?;
    let workspace = Workspace::new(temp.path().to_path_buf(), WorkspaceMode::ReadWrite);

    let spec = CommandSpec::new("infloop", Vec::<String>::new());
    let limits = Limits {
        epoch_deadline: Duration::from_millis(50),
        memory_bytes: 512 * 1024 * 1024,
    };

    let result = run_command_with_limits(&registry, &workspace, &spec, &limits).await;
    assert!(
        result.is_err(),
        "expected infinite loop to fail by epoch deadline"
    );
    let err = result.unwrap_err();
    println!("Epoch error Display: {err}");
    println!("Epoch error Alt: {err:#}");
    for (i, cause) in err.chain().enumerate() {
        println!("Epoch error Cause {i}: {cause}");
    }
    assert!(
        format!("{err:#}").contains("epoch")
            || format!("{err:#}").contains("trap")
            || format!("{err:#}").contains("interrupt")
            || err.downcast_ref::<wasmtime::Trap>().is_some(),
        "expected error about epoch deadline or trap, got: {err:#}"
    );

    Ok(())
}

#[tokio::test]
async fn test_memory_cap_traps_growing_allocation() -> anyhow::Result<()> {
    // Component that attempts to grow memory beyond the 1-page cap (64 KiB = 65536 bytes)
    let wat = r#"
        (component
            (type $run-sig (func (result (result))))
            (core module $m
                (memory (export "mem") 1)
                (func (export "run") (result i32)
                    ;; grow by 10 pages (640 KiB)
                    (memory.grow (i32.const 10))
                    (drop)
                    (i32.const 0)
                )
            )
            (core instance $i (instantiate $m))
            (func $r (type $run-sig)
                (canon lift (core func $i "run"))
            )
            (instance $run_inst (export "run" (func $r)))
            (export "wasi:cli/run@0.2.12" (instance $run_inst))
        )
    "#;
    let bytes = wat::parse_str(wat)?;
    let temp = tempfile::tempdir()?;
    let wasm_path = temp.path().join("memtest.wasm");
    std::fs::write(&wasm_path, bytes)?;

    let registry = Registry::load(temp.path())?;
    let workspace = Workspace::new(temp.path().to_path_buf(), WorkspaceMode::ReadWrite);

    let spec = CommandSpec::new("memtest", Vec::<String>::new());
    // Limit to 64 KiB (1 page) so growing by 10 pages triggers memory_growing Err
    let limits = Limits {
        epoch_deadline: Duration::from_secs(5),
        memory_bytes: 64 * 1024,
    };

    let result = run_command_with_limits(&registry, &workspace, &spec, &limits).await;
    assert!(result.is_err(), "expected memory cap exceeded to trap");
    let err = result.unwrap_err();
    let err_str = err.to_string();
    println!("Display: {err}");
    println!("Alt: {err:#}");
    for (i, cause) in err.chain().enumerate() {
        println!("Cause {i}: {cause}");
    }
    assert!(
        format!("{err:#}").contains("memory limit exceeded") || err_str.contains("trap"),
        "expected memory limit trap error, got: {err_str}"
    );

    Ok(())
}

#[tokio::test]
async fn test_memory_cap_is_aggregate() -> anyhow::Result<()> {
    // WAT command component instantiating two core modules, each with (memory 2).
    // Total requested = 4 pages (262144 bytes).
    // Cap is 3 pages (196608 bytes). Instantiation must fail even though neither memory individually exceeds 196608 bytes.
    let wat = r#"
        (component
            (type $run-sig (func (result (result))))
            (core module $m1
                (memory (export "mem1") 2)
            )
            (core module $m2
                (memory (export "mem2") 2)
            )
            (core instance $i1 (instantiate $m1))
            (core instance $i2 (instantiate $m2))
            (core module $mrun
                (func (export "run") (result i32)
                    (i32.const 0)
                )
            )
            (core instance $irun (instantiate $mrun))
            (func $r (type $run-sig)
                (canon lift (core func $irun "run"))
            )
            (instance $run_inst (export "run" (func $r)))
            (export "wasi:cli/run@0.2.12" (instance $run_inst))
        )
    "#;
    let bytes = wat::parse_str(wat)?;
    let temp = tempfile::tempdir()?;
    let wasm_path = temp.path().join("multimem.wasm");
    std::fs::write(&wasm_path, bytes)?;

    let registry = Registry::load(temp.path())?;
    let workspace = Workspace::new(temp.path().to_path_buf(), WorkspaceMode::ReadWrite);

    let spec = CommandSpec::new("multimem", Vec::<String>::new());
    let limits = Limits {
        epoch_deadline: Duration::from_secs(5),
        memory_bytes: 3 * 65536,
    };

    let result = run_command_with_limits(&registry, &workspace, &spec, &limits).await;
    assert!(
        result.is_err(),
        "expected instantiation to fail due to aggregate memory limit"
    );
    let err = result.unwrap_err();
    assert!(
        format!("{err:#}").contains("memory limit exceeded"),
        "expected error about memory limit exceeded, got: {err:#}"
    );

    Ok(())
}

#[test]
fn test_memory_limiter_rollback_and_overflow() -> anyhow::Result<()> {
    use molecule_host::limits::MemoryLimiter;
    use wasmtime::{Engine, Memory, MemoryType, ResourceLimiter, Store};

    let engine = Engine::default();
    let mut store = Store::new(&engine, MemoryLimiter::new(3 * 65536));
    store.limiter(|s| s);

    // Creates a 1-page memory with maximum 1
    let mem1 = Memory::new(&mut store, MemoryType::new(1, Some(1)))?;
    assert_eq!(store.data().allocated_bytes(), 65536);

    // Tries grow(1) (must fail)
    let grow_res = mem1.grow(&mut store, 1);
    assert!(grow_res.is_err());
    assert_eq!(store.data().allocated_bytes(), 65536);

    // Creates a 2-page memory (must succeed)
    let _mem2 = Memory::new(&mut store, MemoryType::new(2, None))?;
    assert_eq!(store.data().allocated_bytes(), 3 * 65536);

    // Rejects another 1-page memory
    let mem3_res = Memory::new(&mut store, MemoryType::new(1, None));
    assert!(mem3_res.is_err());

    // Checked-add overflow unit assertion
    let mut limiter = MemoryLimiter::new(usize::MAX);
    limiter.allocated_bytes = usize::MAX - 10;
    let overflow_res = limiter.memory_growing(0, 20, None);
    assert!(overflow_res.is_err());
    let err = overflow_res.unwrap_err();
    assert!(err.to_string().contains("aggregate overflow"));

    Ok(())
}

#[tokio::test]
async fn test_each_run_gets_fresh_store() -> anyhow::Result<()> {
    // Component with a mutable core global counter.
    // If stores are fresh, each run sees $counter == 0, sets it to 1, and exits with 0.
    // If store state were reused across runs, the second run would see $counter != 0 and exit with 1.
    let wat = r#"
        (component
            (type $run-sig (func (result (result))))
            (core module $m
                (global $counter (mut i32) (i32.const 0))
                (func (export "run") (result i32)
                    (global.get $counter)
                    (if (result i32)
                        (then (i32.const 1))
                        (else
                            (global.set $counter (i32.const 1))
                            (i32.const 0)
                        )
                    )
                )
            )
            (core instance $i (instantiate $m))
            (func $r (type $run-sig)
                (canon lift (core func $i "run"))
            )
            (instance $run_inst (export "run" (func $r)))
            (export "wasi:cli/run@0.2.12" (instance $run_inst))
        )
    "#;
    let bytes = wat::parse_str(wat)?;
    let temp = tempfile::tempdir()?;
    let wasm_path = temp.path().join("freshstore.wasm");
    std::fs::write(&wasm_path, bytes)?;

    let registry = Registry::load(temp.path())?;
    let workspace = Workspace::new(temp.path().to_path_buf(), WorkspaceMode::ReadWrite);
    let spec = CommandSpec::new("freshstore", Vec::<String>::new());

    let out1 = run_command_with_limits(&registry, &workspace, &spec, &Limits::default()).await?;
    assert_eq!(out1.code, 0, "first run should succeed with code 0");

    let out2 = run_command_with_limits(&registry, &workspace, &spec, &Limits::default()).await?;
    assert_eq!(
        out2.code, 0,
        "second run should also see fresh store state and succeed with code 0"
    );

    Ok(())
}

#[tokio::test]
async fn test_sockets_fail_to_instantiate() -> anyhow::Result<()> {
    // A component importing from wasi:sockets/tcp@0.2.12 must fail to instantiate
    // because add_wasi_to_linker never links wasi:sockets
    let wat = r#"
        (component
            (type $t (func))
            (import "wasi:sockets/tcp@0.2.12" (instance $tcp
                (export "start-bind" (func (type $t)))
            ))
        )
    "#;
    let bytes = wat::parse_str(wat)?;

    let mut config = Config::new();
    config.wasm_component_model(true);
    let engine = Engine::new(&config)?;
    let component = Component::from_binary(&engine, &bytes)?;

    struct DummyState;
    impl wasmtime_wasi::WasiView for DummyState {
        fn ctx(&mut self) -> wasmtime_wasi::WasiCtxView<'_> {
            unimplemented!()
        }
    }

    let mut linker = Linker::<DummyState>::new(&engine);
    add_wasi_to_linker(&mut linker)?;

    let mut store = wasmtime::Store::new(&engine, DummyState);
    let instantiate_res = linker.instantiate_async(&mut store, &component).await;

    assert!(
        instantiate_res.is_err(),
        "component importing wasi:sockets must fail instantiation"
    );
    let err_str = instantiate_res.unwrap_err().to_string();
    assert!(
        err_str.contains("wasi:sockets"),
        "error should mention missing wasi:sockets, got: {err_str}"
    );

    Ok(())
}

#[test]
fn test_subdir_rejects_path_traversal_and_absolute_paths() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let ws = Workspace::new(temp.path().to_path_buf(), WorkspaceMode::ReadWrite);

    // Reject parent traversal
    assert!(
        ws.subdir("../outside").is_err(),
        "subdir must reject `../outside`"
    );
    assert!(
        ws.subdir("foo/../../bar").is_err(),
        "subdir must reject traversal attempting to escape root"
    );

    // Reject absolute paths
    assert!(
        ws.subdir("/etc").is_err(),
        "subdir must reject absolute path `/etc`"
    );

    // Subdir within workspace must succeed
    let valid_sub = temp.path().join("sub");
    std::fs::create_dir(&valid_sub)?;
    let sub_ws = ws.subdir("sub")?;
    assert_eq!(sub_ws.root(), valid_sub.canonicalize()?);

    // Nested missing-directory creation
    let nested_sub = ws.subdir("nested/missing/dir")?;
    assert!(nested_sub.root().exists());

    // Symlink pointing outside rejected
    let outside_dir = tempfile::tempdir()?;
    let sym_path = temp.path().join("out_sym");
    #[cfg(unix)]
    std::os::unix::fs::symlink(outside_dir.path(), &sym_path)?;
    assert!(ws.subdir("out_sym").is_err());

    Ok(())
}

#[tokio::test]
async fn test_subdir_race_symlink_replacement() -> anyhow::Result<()> {
    let temp_build = tempfile::tempdir()?;
    let src_path = temp_build.path().join("main.rs");
    let wasm_path = temp_build.path().join("check_inside.wasm");
    std::fs::write(
        &src_path,
        r#"
use std::fs;

fn main() {
    let inside = fs::read_to_string("/work/inside.txt").expect("failed to read inside.txt");
    if inside != "inside_secret" {
        std::process::exit(1);
    }
    if fs::metadata("/work/secret.txt").is_ok() {
        std::process::exit(2);
    }
}
"#,
    )?;

    let status = std::process::Command::new("rustc")
        .args(["--edition", "2021", "--target", "wasm32-wasip2", "-o"])
        .arg(&wasm_path)
        .arg(&src_path)
        .status()?;
    assert!(
        status.success(),
        "failed to compile wasm32-wasip2 test component"
    );

    let wasm_bytes = std::fs::read(&wasm_path)?;
    let temp_reg = tempfile::tempdir()?;
    std::fs::write(temp_reg.path().join("check_inside.wasm"), wasm_bytes)?;
    let registry = Registry::load(temp_reg.path())?;

    let temp_parent = tempfile::tempdir()?;
    let ws = Workspace::new(temp_parent.path().to_path_buf(), WorkspaceMode::ReadWrite);

    // Create child containing inside.txt
    let child_path = temp_parent.path().join("child");
    std::fs::create_dir(&child_path)?;
    std::fs::write(child_path.join("inside.txt"), "inside_secret")?;

    // Obtain sub_ws
    let sub_ws = ws.subdir("child")?;

    // Rename child to backup
    let backup_path = temp_parent.path().join("child_backup");
    std::fs::rename(&child_path, &backup_path)?;

    // Create outside directory with secret.txt
    let temp_outside = tempfile::tempdir()?;
    std::fs::write(temp_outside.path().join("secret.txt"), "outside_secret")?;

    // Replace original name with symlink to outside directory
    #[cfg(unix)]
    std::os::unix::fs::symlink(temp_outside.path(), &child_path)?;

    // Run command through sub_ws: asserts /work/inside.txt equals inside bytes and /work/secret.txt cannot be read
    let spec = CommandSpec::new("check_inside", Vec::<String>::new());
    let out = run_command_with_limits(&registry, &sub_ws, &spec, &Limits::default()).await?;
    assert_eq!(
        out.code,
        0,
        "expected exit code 0, stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    Ok(())
}

#[test]
fn test_add_to_linker_compiles_with_test_local_store_type() -> anyhow::Result<()> {
    struct CustomEmbedderState {
        run_state: Arc<RunState>,
    }

    let mut config = Config::new();
    config.wasm_component_model(true);
    let engine = Engine::new(&config)?;

    let mut linker = Linker::<CustomEmbedderState>::new(&engine);
    add_to_linker(&mut linker, |s| s.run_state.clone())?;

    Ok(())
}

#[tokio::test]
async fn test_command_and_process_skills_preopen() -> anyhow::Result<()> {
    use molecule_host::bindings::molecule::process::spawn::{
        Host as ProcessHost, HostChild as ProcessHostChild, SpawnRequest,
    };
    use molecule_host::process::{OutputChunk, run_command_with_options};

    // 1. Prepare skills directory with /skills/x/SKILL.md
    let temp_skills = tempfile::tempdir()?;
    let skill_sub = temp_skills.path().join("x");
    std::fs::create_dir_all(&skill_sub)?;
    let skill_content = b"name: test-skill\ndescription: demo skill for preopen verification\n";
    std::fs::write(skill_sub.join("SKILL.md"), skill_content)?;

    // 2. Compile a genuine wasm32-wasip2 component that reads /skills/x/SKILL.md and prints to stdout
    let temp_build = tempfile::tempdir()?;
    let src_path = temp_build.path().join("main.rs");
    let wasm_path = temp_build.path().join("cat_skill.wasm");
    std::fs::write(
        &src_path,
        r#"
use std::fs;

fn main() {
    match fs::read_to_string("/skills/x/SKILL.md") {
        Ok(content) => {
            use std::io::Write;
            std::io::stdout().write_all(content.as_bytes()).expect("failed to write stdout");
        }
        Err(_) => {
            std::process::exit(1);
        }
    }
}
"#,
    )?;

    let status = std::process::Command::new("rustc")
        .args(["--edition", "2021", "--target", "wasm32-wasip2", "-o"])
        .arg(&wasm_path)
        .arg(&src_path)
        .status()?;
    assert!(
        status.success(),
        "failed to compile wasm32-wasip2 test component"
    );

    let wasm_bytes = std::fs::read(&wasm_path)?;
    let temp_reg = tempfile::tempdir()?;
    std::fs::write(temp_reg.path().join("cat_skill.wasm"), wasm_bytes)?;
    let registry = Registry::load(temp_reg.path())?;

    let temp_work = tempfile::tempdir()?;
    let ws = Workspace::new(temp_work.path().to_path_buf(), WorkspaceMode::ReadWrite)
        .with_skills_dir(Some(temp_skills.path().to_path_buf()));
    assert_eq!(ws.skills_dir(), Some(temp_skills.path()));

    let spec = CommandSpec::new("cat_skill", Vec::<String>::new());

    // 3. run_command_with_limits inherits workspace.skills_dir(), verifies stdout matches exact bytes
    let out = run_command_with_limits(&registry, &ws, &spec, &Limits::default()).await?;
    assert_eq!(out.code, 0);
    assert_eq!(out.stdout, skill_content);

    // 4. Without skills_dir preopen, reading /skills/x/SKILL.md fails and exits non-zero
    let ws_no_skills = Workspace::new(temp_work.path().to_path_buf(), WorkspaceMode::ReadWrite);
    let out_no_skills =
        run_command_with_options(&registry, &ws_no_skills, &spec, &Limits::default(), None).await?;
    assert_ne!(out_no_skills.code, 0);

    // 5. run_command_with_options with explicit skills_dir override succeeds and outputs exact bytes
    let out_override = run_command_with_options(
        &registry,
        &ws_no_skills,
        &spec,
        &Limits::default(),
        Some(temp_skills.path()),
    )
    .await?;
    assert_eq!(out_override.code, 0);
    assert_eq!(out_override.stdout, skill_content);

    // 6. Direct host-side process::spawn_command execution with skills preopen
    let mut child = molecule_host::process::spawn_command(
        &registry,
        &ws,
        &spec,
        &Limits::default(),
        ws.skills_dir(),
    );
    let mut stdout_accum = Vec::new();
    while let Some(chunk) = child.read().await {
        if let OutputChunk::Stdout(chunk_bytes) = chunk {
            stdout_accum.extend_from_slice(&chunk_bytes);
        }
    }
    let exit_code = child.wait().await;
    assert_eq!(exit_code, 0);
    assert_eq!(stdout_accum, skill_content);

    // 7. Direct host-side molecule:process/spawn via RunState with skills preopen
    let mut run_state = Arc::new(RunState::new(
        ws.clone(),
        registry.clone(),
        Limits::default(),
        "events",
    ));
    let child_handle = ProcessHost::spawn(
        &mut run_state,
        SpawnRequest {
            name: "cat_skill".to_string(),
            args: vec![],
            env: vec![],
            cwd: "/work".to_string(),
            stdin: vec![],
        },
    )
    .await
    .map_err(|e| anyhow::anyhow!("{e}"))?;

    let child_rep = child_handle.rep();
    let mut state_stdout = Vec::new();
    while let Some(chunk) = ProcessHostChild::read(
        &mut run_state,
        wasmtime::component::Resource::new_borrow(child_rep),
    )
    .await
    {
        if let OutputChunk::Stdout(chunk_bytes) = chunk {
            state_stdout.extend_from_slice(&chunk_bytes);
        }
    }
    let state_exit_code = ProcessHostChild::wait(
        &mut run_state,
        wasmtime::component::Resource::new_borrow(child_rep),
    )
    .await;
    ProcessHostChild::drop(&mut run_state, child_handle).await?;
    assert_eq!(state_exit_code, 0);
    assert_eq!(state_stdout, skill_content);

    Ok(())
}

const LOOPING_AGENT_WAT: &str = r#"
        (component
            (type $limits (record
                (field "max-turns" u32)
                (field "deadline-ms" u64)
                (field "child-max-turns" (option u32))
                (field "context-window" u32)
                (field "spawn-depth-remaining" u32)
                (field "spawn-max-concurrency" u32)
            ))
            (type $action-space (enum "tools" "bash"))
            (type $config (record
                (field "system-prompt" string)
                (field "action-space" $action-space)
                (field "limits" $limits)
                (field "answer-schema" (option string))
                (field "plan" bool)
                (field "reasoning-effort" (option string))
                (field "cache-key" (option string))
                (field "answer-repair-attempts" (option u32))
                (field "max-identical-failures" (option u32))
                (field "shell-enabled" bool)
            ))
            (type $u8-list (list u8))
            (type $request (record
                (field "input" string)
                (field "config" $config)
                (field "session" (option $u8-list))
            ))
            (type $usage (record
                (field "input-tokens" u64)
                (field "output-tokens" u64)
                (field "cached-input-tokens" (option u64))
            ))
            (type $status (enum "completed" "canceled" "failed" "stuck" "max-turns" "deadline"))
            (type $outcome (record
                (field "status" $status)
                (field "answer" string)
                (field "session" $u8-list)
                (field "usage" $usage)
            ))
            (type $run-func (func
                (param "req" $request)
                (result (result $outcome (error string)))
            ))
            (core module $m
                (memory (export "memory") 1)
                (func (export "realloc") (param i32 i32 i32 i32) (result i32) (i32.const 1024))
                (func (export "run") (param i32) (result i32)
                    (loop (br 0))
                    (i32.const 0)
                )
            )
            (core instance $i (instantiate $m))
            (alias core export $i "memory" (core memory $mem))
            (alias core export $i "realloc" (core func $realloc))
            (func $f (type $run-func)
                (canon lift (core func $i "run") (memory $mem) (realloc $realloc) string-encoding=utf8)
            )
            (instance $run_inst
                (export "limits" (type $limits))
                (export "action-space" (type $action-space))
                (export "config" (type $config))
                (export "request" (type $request))
                (export "usage" (type $usage))
                (export "status" (type $status))
                (export "outcome" (type $outcome))
                (export "run" (func $f))
            )
            (export "molecule:agent/run@0.1.0" (instance $run_inst))
        )
"#;

fn dummy_run_request() -> RunRequest {
    RunRequest {
        input: "test".to_string(),
        config: AgentConfig {
            system_prompt: "prompt".to_string(),
            action_space: ActionSpace::Tools,
            shell_enabled: true,
            limits: AgentLimits {
                max_turns: 10,
                deadline_ms: 10000,
                context_window: 1000,
                spawn_depth_remaining: 0,
                spawn_max_concurrency: 0,
                child_max_turns: None,
            },
            answer_schema: None,
            plan: false,
            reasoning_effort: None,
            cache_key: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        },
        session: None,
    }
}

#[tokio::test]
async fn test_cancel_isolation_two_runs() -> anyhow::Result<()> {
    let temp_reg = tempfile::tempdir()?;
    let registry = Registry::load(temp_reg.path())?;

    let component_bytes = wat::parse_str(LOOPING_AGENT_WAT)?;

    let host_config = HostConfig::new(registry).limits(Limits {
        epoch_deadline: Duration::from_secs(10),
        memory_bytes: 512 * 1024 * 1024,
    });
    let host = Host::new(host_config);

    let temp_ws_a = tempfile::tempdir()?;
    let ws_a = Workspace::new(temp_ws_a.path().to_path_buf(), WorkspaceMode::ReadWrite);
    let temp_ws_b = tempfile::tempdir()?;
    let ws_b = Workspace::new(temp_ws_b.path().to_path_buf(), WorkspaceMode::ReadWrite);

    let mut handle_a = host.run_agent(&component_bytes, ws_a, dummy_run_request());
    handle_a.set_grace_period(Duration::from_millis(50));
    let handle_b = host.run_agent(&component_bytes, ws_b, dummy_run_request());

    // Cancel run A
    handle_a.cancel("cancel A");

    // Run A must fail with cancel error
    let res_a = handle_a.join().await;
    assert!(
        res_a.is_err(),
        "Run A should have failed due to cancellation"
    );
    let err_a = res_a.unwrap_err();
    assert!(
        format!("{err_a:#}").contains("run canceled"),
        "Expected 'run canceled' error on A, got: {err_a:#}"
    );

    // B's infinite loop only ends at its own 10 s deadline or a cancel, so its join must
    // still be pending after A was killed. Dropping a timed-out join leaves B detached to
    // run out its deadline, which is the outcome this test allows.
    let b_join = tokio::time::timeout(Duration::from_millis(200), handle_b.join()).await;
    assert!(
        b_join.is_err(),
        "run B completed while only run A was killed: {b_join:?}"
    );

    Ok(())
}

/// A looping agent on a single-threaded runtime must not starve the cancel grace timer.
#[tokio::test(flavor = "current_thread")]
async fn test_looping_agent_yields_so_cancel_grace_fires_promptly() -> anyhow::Result<()> {
    let temp_reg = tempfile::tempdir()?;
    let registry = Registry::load(temp_reg.path())?;
    let component_bytes = wat::parse_str(LOOPING_AGENT_WAT)?;

    let host = Host::new(HostConfig::new(registry).limits(Limits {
        epoch_deadline: Duration::from_secs(10),
        memory_bytes: 512 * 1024 * 1024,
    }));
    let temp_ws = tempfile::tempdir()?;
    let ws = Workspace::new(temp_ws.path().to_path_buf(), WorkspaceMode::ReadWrite);

    let mut handle = host.run_agent(&component_bytes, ws, dummy_run_request());
    handle.set_grace_period(Duration::from_millis(50));

    // Let the agent enter its Wasm loop before cancelling.
    tokio::time::sleep(Duration::from_millis(20)).await;

    let (fired_tx, fired_rx) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        let start = std::time::Instant::now();
        tokio::time::sleep(Duration::from_millis(30)).await;
        let _ = fired_tx.send(start.elapsed());
    });
    handle.cancel("cancel loop");

    let elapsed = fired_rx.await?;
    assert!(
        elapsed < Duration::from_millis(300),
        "timer fired after {elapsed:?}: agent loop starved the runtime"
    );

    let err = tokio::time::timeout(Duration::from_secs(5), handle.join())
        .await
        .expect("canceled run must be killed by the grace timer within 5 s")
        .expect_err("canceled run must fail");
    assert!(format!("{err:#}").contains("run canceled"), "got: {err:#}");

    Ok(())
}

#[tokio::test]
async fn test_stream_output_is_bounded_without_reader() -> anyhow::Result<()> {
    let temp_build = tempfile::tempdir()?;
    let src_path = temp_build.path().join("main.rs");
    let wasm_path = temp_build.path().join("prolific.wasm");
    std::fs::write(
        &src_path,
        r#"
use std::io::Write;

fn main() {
    let chunk = vec![b'a'; 8192];
    let count: usize = std::env::args().nth(1).unwrap().parse().unwrap();
    for _ in 0..count {
        if std::io::stdout().write_all(&chunk).is_err() {
            break;
        }
    }
}
"#,
    )?;

    let status = std::process::Command::new("rustc")
        .args(["--edition", "2021", "--target", "wasm32-wasip2", "-o"])
        .arg(&wasm_path)
        .arg(&src_path)
        .status()?;
    assert!(
        status.success(),
        "failed to compile wasm32-wasip2 test component"
    );

    let wasm_bytes = std::fs::read(&wasm_path)?;
    let temp_reg = tempfile::tempdir()?;
    std::fs::write(temp_reg.path().join("prolific.wasm"), wasm_bytes)?;
    let registry = Registry::load(temp_reg.path())?;

    let temp_work = tempfile::tempdir()?;
    let ws = Workspace::new(temp_work.path().to_path_buf(), WorkspaceMode::ReadWrite);

    for (count, expected_code) in [(512, 0), (1536, -1)] {
        let spec = CommandSpec::new("prolific", vec![count.to_string()]);
        let limits = Limits {
            epoch_deadline: Duration::from_secs(5),
            memory_bytes: 512 * 1024 * 1024,
        };

        let mut child = molecule_host::process::spawn_command(&registry, &ws, &spec, &limits, None);
        let code = tokio::time::timeout(Duration::from_secs(10), child.wait())
            .await
            .expect("wait() timed out");
        assert_eq!(code, expected_code, "unexpected exit for {count} chunks");

        let mut total_bytes = 0;
        while let Some(chunk) = child.read().await {
            let len = match chunk {
                molecule_host::process::OutputChunk::Stdout(b) => b.len(),
                molecule_host::process::OutputChunk::Stderr(b) => b.len(),
            };
            assert!(len <= 16 * 1024, "chunk len {len} exceeds 16 KiB");
            total_bytes += len;
        }
        assert!(
            total_bytes <= molecule_host::process::OUTPUT_CAP_BYTES,
            "output exceeded the retained stream cap: {total_bytes} bytes"
        );
        if expected_code == 0 {
            assert_eq!(total_bytes, count * 8192, "successful output was lost");
        } else {
            assert!(total_bytes > 0, "overflow discarded all output");
        }
    }

    Ok(())
}

#[tokio::test]
async fn test_run_resources_bounds_children_and_streams() -> anyhow::Result<()> {
    use molecule_host::bindings::molecule::model::chat::{Host as ChatHost, HostCompletionStream};
    use molecule_host::bindings::molecule::process::spawn::{
        Host as ProcessHost, HostChild as ProcessHostChild, SpawnRequest,
    };
    use molecule_host::hooks::{
        ChatRequest, Completion, ModelCompletionStream, ModelDelta, ModelProvider, SpawnPolicy,
    };

    let temp_reg = tempfile::tempdir()?;
    let registry = Registry::load(temp_reg.path())?;
    let temp_work = tempfile::tempdir()?;
    let ws = Workspace::new(temp_work.path().to_path_buf(), WorkspaceMode::ReadWrite);

    // 1. Child process cap enforcement
    let config = HostConfig::new(registry.clone()).spawn_policy(SpawnPolicy {
        max_depth: 0,
        max_concurrency: 2,
    });
    let mut state = Arc::new(RunState::from_config(&config, ws.clone(), "root"));

    let spawn_req = |name: &str| SpawnRequest {
        name: name.to_string(),
        args: vec![],
        env: vec![],
        cwd: "/work".to_string(),
        stdin: vec![],
    };

    let child1 = ProcessHost::spawn(&mut state, spawn_req("cmd1"))
        .await
        .expect("child1 should spawn");
    let child2 = ProcessHost::spawn(&mut state, spawn_req("cmd2"))
        .await
        .expect("child2 should spawn");

    // Third spawn exceeds cap of 2
    let child3_err = ProcessHost::spawn(&mut state, spawn_req("cmd3"))
        .await
        .expect_err("child3 should exceed cap");
    assert!(
        child3_err.contains("maximum concurrent child processes (2) exceeded"),
        "expected cap error, got: {child3_err}"
    );

    // Drop child1 to release capacity
    ProcessHostChild::drop(&mut state, child1).await?;

    // Now child3 can spawn successfully
    let child3 = ProcessHost::spawn(&mut state, spawn_req("cmd3"))
        .await
        .expect("child3 should spawn after capacity released");

    // Clean up
    ProcessHostChild::drop(&mut state, child2).await?;
    ProcessHostChild::drop(&mut state, child3).await?;

    // 2. Completion stream cap enforcement
    struct MockStream;
    #[async_trait::async_trait]
    impl ModelCompletionStream for MockStream {
        async fn next_delta(&mut self) -> anyhow::Result<Option<ModelDelta>> {
            Ok(None)
        }
        async fn finish(&mut self) -> anyhow::Result<Completion> {
            Ok(Completion {
                id: "c1".to_string(),
                message: molecule_host::hooks::Message {
                    role: molecule_host::hooks::Role::Assistant,
                    content: "done".to_string(),
                    blocks: Vec::new(),
                    reasoning: None,
                    reasoning_blocks_json: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                    is_error: false,
                },
                usage: molecule_host::hooks::Usage {
                    input_tokens: 0,
                    output_tokens: 0,
                    cached_input_tokens: None,
                },
            })
        }
    }

    struct MockProvider;
    #[async_trait::async_trait]
    impl ModelProvider for MockProvider {
        async fn complete(
            &self,
            _request: ChatRequest,
        ) -> anyhow::Result<Box<dyn ModelCompletionStream>> {
            Ok(Box::new(MockStream))
        }
    }

    let mut state_with_streams =
        Arc::new(RunState::new(ws, registry, Limits::default(), "root").with_max_streams(2));
    // Set mock model provider directly
    Arc::get_mut(&mut state_with_streams)
        .unwrap()
        .model_provider = Some(Arc::new(MockProvider));

    let dummy_chat_req = ChatRequest {
        messages: vec![],
        tools: vec![],
        max_tokens: None,
        tool_choice: molecule_host::hooks::ToolChoice::Auto,
        reasoning_effort: None,
        cache_key: None,
    };

    let stream1 = ChatHost::complete(&mut state_with_streams, dummy_chat_req.clone())
        .await
        .expect("stream1 should succeed");
    let stream2 = ChatHost::complete(&mut state_with_streams, dummy_chat_req.clone())
        .await
        .expect("stream2 should succeed");

    // Third complete exceeds cap of 2
    let stream3_err = ChatHost::complete(&mut state_with_streams, dummy_chat_req.clone())
        .await
        .expect_err("stream3 should exceed cap");
    assert!(
        stream3_err
            .message
            .contains("maximum concurrent completion streams (2) exceeded"),
        "expected cap error, got: {stream3_err:?}"
    );

    // Drop stream1 to release capacity
    HostCompletionStream::drop(&mut state_with_streams, stream1).await?;

    // Now stream3 can be created successfully
    let stream3 = ChatHost::complete(&mut state_with_streams, dummy_chat_req)
        .await
        .expect("stream3 should succeed after capacity released");

    // Clean up
    HostCompletionStream::drop(&mut state_with_streams, stream2).await?;
    HostCompletionStream::drop(&mut state_with_streams, stream3).await?;

    Ok(())
}

#[test]
fn test_missing_skills_dir_fails_preopen_closed() -> anyhow::Result<()> {
    let temp_work = tempfile::tempdir()?;
    let missing_skills = temp_work.path().join("no-such-skills");
    let ws = Workspace::new(temp_work.path().to_path_buf(), WorkspaceMode::ReadWrite)
        .with_skills_dir(Some(missing_skills));

    let mut builder = wasmtime_wasi::WasiCtxBuilder::new();
    let err = ws
        .apply_to_wasi(&mut builder)
        .expect_err("a configured skills dir that cannot be opened must fail the preopen");
    assert!(format!("{err:#}").contains("skills"), "got: {err:#}");

    Ok(())
}

/// Relative guest paths follow `CommandSpec.cwd` through the `.` preopen.
/// Removing that preopen makes both assertions fail: wasi-libc resolves them
/// against `/`, and `initial-cwd` does not change that.
#[tokio::test]
async fn test_relative_paths_follow_command_cwd() -> anyhow::Result<()> {
    use molecule_host::process::{OutputChunk, run_command_with_options, spawn_command};

    let temp_build = tempfile::tempdir()?;
    let src_path = temp_build.path().join("main.rs");
    let wasm_path = temp_build.path().join("cat_rel.wasm");
    std::fs::write(
        &src_path,
        r#"
fn main() {
    if std::env::args().nth(2).as_deref() == Some("deny-write") {
        assert!(std::fs::write("cwd-write", b"forbidden").is_err());
    }
    let path = std::env::args().nth(1).expect("path argument");
    match std::fs::read(&path) {
        Ok(bytes) => std::io::Write::write_all(&mut std::io::stdout(), &bytes).expect("stdout"),
        Err(_) => std::process::exit(1),
    }
}
"#,
    )?;
    let status = std::process::Command::new("rustc")
        .args(["--edition", "2021", "--target", "wasm32-wasip2", "-o"])
        .arg(&wasm_path)
        .arg(&src_path)
        .status()?;
    assert!(status.success(), "failed to compile wasm32-wasip2 cat_rel");

    let temp_reg = tempfile::tempdir()?;
    std::fs::write(
        temp_reg.path().join("cat_rel.wasm"),
        std::fs::read(&wasm_path)?,
    )?;
    let registry = Registry::load(temp_reg.path())?;

    let temp_work = tempfile::tempdir()?;
    std::fs::write(temp_work.path().join("README.md"), b"root readme\n")?;
    std::fs::create_dir_all(temp_work.path().join("sub"))?;
    std::fs::write(temp_work.path().join("sub/README.md"), b"sub readme\n")?;
    let ws = Workspace::new(temp_work.path().to_path_buf(), WorkspaceMode::ReadWrite);

    let root_spec = CommandSpec {
        cwd: "/work".to_string(),
        ..CommandSpec::new("cat_rel", ["README.md"])
    };
    let sub_spec = CommandSpec {
        cwd: "/work/sub".to_string(),
        ..CommandSpec::new("cat_rel", ["README.md"])
    };

    let root_out =
        run_command_with_options(&registry, &ws, &root_spec, &Limits::default(), None).await?;
    assert_eq!(
        root_out.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&root_out.stderr)
    );
    assert_eq!(root_out.stdout, b"root readme\n");

    let sub_out =
        run_command_with_options(&registry, &ws, &sub_spec, &Limits::default(), None).await?;
    assert_eq!(
        sub_out.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&sub_out.stderr)
    );
    assert_eq!(sub_out.stdout, b"sub readme\n");

    for spec in [&root_spec, &sub_spec] {
        let expect = if spec.cwd == "/work" {
            b"root readme\n".as_slice()
        } else {
            b"sub readme\n".as_slice()
        };
        let mut child = spawn_command(&registry, &ws, spec, &Limits::default(), None);
        let mut stdout = Vec::new();
        while let Some(chunk) = child.read().await {
            if let OutputChunk::Stdout(bytes) = chunk {
                stdout.extend_from_slice(&bytes);
            }
        }
        let code = child.wait().await;
        assert_eq!(code, 0, "spawn cwd {} failed", spec.cwd);
        assert_eq!(stdout, expect, "spawn cwd {}", spec.cwd);
    }

    let readonly = Workspace::new(temp_work.path().to_path_buf(), WorkspaceMode::ReadOnly);
    for cwd in ["/work", "/work/sub"] {
        let spec = CommandSpec {
            cwd: cwd.to_string(),
            ..CommandSpec::new("cat_rel", ["README.md", "deny-write"])
        };
        let out =
            run_command_with_options(&registry, &readonly, &spec, &Limits::default(), None).await?;
        assert_eq!(out.code, 0, "read-only cwd {cwd}");
        let mut child = spawn_command(&registry, &readonly, &spec, &Limits::default(), None);
        while child.read().await.is_some() {}
        assert_eq!(child.wait().await, 0, "read-only spawn cwd {cwd}");
    }
    assert!(!temp_work.path().join("cwd-write").exists());
    assert!(!temp_work.path().join("sub/cwd-write").exists());

    let outside = tempfile::tempdir()?;
    #[cfg(unix)]
    std::os::unix::fs::symlink(outside.path(), temp_work.path().join("escape"))?;
    for cwd in [
        "/",
        "/work-other",
        "/work/../outside",
        "/work/sub/..",
        "/work/escape",
    ] {
        let spec = CommandSpec {
            cwd: cwd.to_string(),
            ..root_spec.clone()
        };
        assert!(
            run_command_with_options(&registry, &ws, &spec, &Limits::default(), None)
                .await
                .is_err(),
            "accepted outside cwd {cwd}"
        );
        let mut child = spawn_command(&registry, &ws, &spec, &Limits::default(), None);
        let mut stderr = Vec::new();
        while let Some(chunk) = child.read().await {
            if let OutputChunk::Stderr(bytes) = chunk {
                stderr.extend_from_slice(&bytes);
            }
        }
        assert_eq!(child.wait().await, 1, "accepted outside spawn cwd {cwd}");
        assert!(String::from_utf8_lossy(&stderr).contains("wasi preopen error"));
    }

    Ok(())
}

#[tokio::test]
async fn test_command_cwd_supports_extra_mounts_and_skills() -> anyhow::Result<()> {
    use molecule_host::process::{OutputChunk, run_command_with_options, spawn_command};
    use molecule_host::workspace::ExtraMount;

    let temp_build = tempfile::tempdir()?;
    let src_path = temp_build.path().join("main.rs");
    let wasm_path = temp_build.path().join("probe_cwd.wasm");
    std::fs::write(
        &src_path,
        r#"
fn main() {
    match std::env::args().nth(2).as_deref() {
        Some("allow-write") => {
            std::fs::write("probe-written.txt", b"ok\n").expect("write should succeed");
        }
        Some("deny-write") => {
            assert!(
                std::fs::write("probe-written.txt", b"forbidden").is_err(),
                "write unexpectedly succeeded in read-only cwd"
            );
        }
        _ => {}
    }
    let path = std::env::args().nth(1).expect("path argument");
    match std::fs::read(&path) {
        Ok(bytes) => std::io::Write::write_all(&mut std::io::stdout(), &bytes).expect("stdout"),
        Err(_) => std::process::exit(1),
    }
}
"#,
    )?;
    let status = std::process::Command::new("rustc")
        .args(["--edition", "2021", "--target", "wasm32-wasip2", "-o"])
        .arg(&wasm_path)
        .arg(&src_path)
        .status()?;
    assert!(
        status.success(),
        "failed to compile wasm32-wasip2 probe_cwd"
    );

    let temp_reg = tempfile::tempdir()?;
    std::fs::write(
        temp_reg.path().join("probe_cwd.wasm"),
        std::fs::read(&wasm_path)?,
    )?;
    let registry = Registry::load(temp_reg.path())?;

    let temp_work = tempfile::tempdir()?;
    let temp_skills = tempfile::tempdir()?;
    std::fs::write(temp_skills.path().join("INDEX.md"), b"skills root\n")?;
    std::fs::create_dir_all(temp_skills.path().join("shopping"))?;
    std::fs::write(
        temp_skills.path().join("shopping/SKILL.md"),
        b"shopping skill\n",
    )?;

    let temp_mem_parent = tempfile::tempdir()?;
    std::fs::write(temp_mem_parent.path().join("note.md"), b"parent mem\n")?;

    let temp_mem = tempfile::tempdir()?;
    std::fs::write(temp_mem.path().join("note.md"), b"personal mem\n")?;
    std::fs::create_dir_all(temp_mem.path().join("journal"))?;
    std::fs::write(temp_mem.path().join("journal/today.md"), b"today entry\n")?;

    let temp_ro = tempfile::tempdir()?;
    std::fs::create_dir_all(temp_ro.path().join("books"))?;
    std::fs::write(temp_ro.path().join("books/cat.txt"), b"annas book\n")?;

    let outside = tempfile::tempdir()?;
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(outside.path(), temp_mem.path().join("escape"))?;
        std::os::unix::fs::symlink(outside.path(), temp_skills.path().join("escape"))?;
    }

    let ws = Workspace::new(temp_work.path().to_path_buf(), WorkspaceMode::ReadWrite)
        .with_skills_dir(Some(temp_skills.path().to_path_buf()))
        .with_mounts([
            ExtraMount::new(
                "/memory",
                temp_mem_parent.path().to_path_buf(),
                WorkspaceMode::ReadOnly,
            )?,
            ExtraMount::new(
                "/memory/personal-shdrch",
                temp_mem.path().to_path_buf(),
                WorkspaceMode::ReadWrite,
            )?,
            ExtraMount::new(
                "/mnt/annas",
                temp_ro.path().to_path_buf(),
                WorkspaceMode::ReadOnly,
            )?,
        ]);

    // RW extra mount root and nested subdir (longest-prefix wins over /memory RO)
    for (cwd, file, expect) in [
        (
            "/memory/personal-shdrch",
            "note.md",
            b"personal mem\n".as_slice(),
        ),
        (
            "/memory/personal-shdrch/journal",
            "today.md",
            b"today entry\n".as_slice(),
        ),
    ] {
        let spec = CommandSpec {
            cwd: cwd.to_string(),
            ..CommandSpec::new("probe_cwd", [file, "allow-write"])
        };
        let out = run_command_with_options(&registry, &ws, &spec, &Limits::default(), None).await?;
        assert_eq!(
            out.code,
            0,
            "cwd {cwd} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(out.stdout, expect);

        let mut child = spawn_command(&registry, &ws, &spec, &Limits::default(), None);
        let mut stdout = Vec::new();
        while let Some(chunk) = child.read().await {
            if let OutputChunk::Stdout(bytes) = chunk {
                stdout.extend_from_slice(&bytes);
            }
        }
        assert_eq!(child.wait().await, 0, "spawn cwd {cwd} failed");
        assert_eq!(stdout, expect);
    }
    assert_eq!(
        std::fs::read(temp_mem.path().join("probe-written.txt"))?,
        b"ok\n"
    );
    assert_eq!(
        std::fs::read(temp_mem.path().join("journal/probe-written.txt"))?,
        b"ok\n"
    );

    // RO extra mounts and /skills (root + subdir) allow reads and refuse writes
    for (cwd, file, expect) in [
        ("/memory", "note.md", b"parent mem\n".as_slice()),
        ("/mnt/annas/books", "cat.txt", b"annas book\n".as_slice()),
        ("/skills", "INDEX.md", b"skills root\n".as_slice()),
        (
            "/skills/shopping",
            "SKILL.md",
            b"shopping skill\n".as_slice(),
        ),
    ] {
        let spec = CommandSpec {
            cwd: cwd.to_string(),
            ..CommandSpec::new("probe_cwd", [file, "deny-write"])
        };
        let out = run_command_with_options(&registry, &ws, &spec, &Limits::default(), None).await?;
        assert_eq!(
            out.code,
            0,
            "RO cwd {cwd} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(out.stdout, expect);
    }
    assert!(!temp_mem_parent.path().join("probe-written.txt").exists());
    assert!(!temp_ro.path().join("books/probe-written.txt").exists());
    assert!(!temp_skills.path().join("probe-written.txt").exists());
    assert!(
        !temp_skills
            .path()
            .join("shopping/probe-written.txt")
            .exists()
    );

    // ReadOnly workspace downgrades even an RW extra mount's cwd to read-only
    let ro_ws = ws.with_mode(WorkspaceMode::ReadOnly);
    let ro_spec = CommandSpec {
        cwd: "/memory/personal-shdrch".to_string(),
        ..CommandSpec::new("probe_cwd", ["note.md", "deny-write"])
    };
    let ro_out =
        run_command_with_options(&registry, &ro_ws, &ro_spec, &Limits::default(), None).await?;
    assert_eq!(
        ro_out.code,
        0,
        "downgraded RO cwd failed: {}",
        String::from_utf8_lossy(&ro_out.stderr)
    );
    assert_eq!(ro_out.stdout, b"personal mem\n");

    // Escapes, symlinks, unmounted prefixes, and nonexistent subdirs are refused
    for bad_cwd in [
        "/memory-other",
        "/memory/personal-shdrch/..",
        "/memory/personal-shdrch/journal/..",
        "/memory/personal-shdrch/escape",
        "/memory/personal-shdrch/nonexistent",
        "/skills/escape",
        "/skills/..",
    ] {
        let spec = CommandSpec {
            cwd: bad_cwd.to_string(),
            ..CommandSpec::new("probe_cwd", ["note.md"])
        };
        assert!(
            run_command_with_options(&registry, &ws, &spec, &Limits::default(), None)
                .await
                .is_err(),
            "accepted invalid mount cwd {bad_cwd}"
        );
    }

    Ok(())
}

#[tokio::test]
async fn test_cancel_from_non_runtime_thread_still_hard_kills_run() -> anyhow::Result<()> {
    let temp_reg = tempfile::tempdir()?;
    let registry = Registry::load(temp_reg.path())?;
    let component_bytes = wat::parse_str(LOOPING_AGENT_WAT)?;
    let host = Host::new(HostConfig::new(registry).limits(Limits {
        epoch_deadline: Duration::from_secs(10),
        memory_bytes: 512 * 1024 * 1024,
    }));
    let temp_ws = tempfile::tempdir()?;
    let ws = Workspace::new(temp_ws.path().to_path_buf(), WorkspaceMode::ReadWrite);

    let mut handle = host.run_agent(&component_bytes, ws, dummy_run_request());
    handle.set_grace_period(Duration::from_millis(50));

    // Cancel from a plain OS thread with no Tokio runtime, as an embedder's
    // signal handler might. It must not panic, and the grace kill must still fire.
    let handle = std::thread::spawn(move || {
        handle.cancel("cancel off the runtime");
        handle
    })
    .join()
    .expect("cancel must not panic outside a runtime");

    let err = tokio::time::timeout(Duration::from_secs(5), handle.join())
        .await
        .expect("run must be killed after the grace period")
        .expect_err("canceled run must fail");
    assert!(
        format!("{err:#}").contains("run canceled"),
        "expected 'run canceled', got: {err:#}"
    );

    Ok(())
}
