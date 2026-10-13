//! THROWAWAY spike: run bash (brush) scripts over a preopened workspace.
//!
//! POST /exec?cwd=/work   body = script; replies with the script's combined
//!                        stdout+stderr, its exit code, and timings.
//! GET  /ping             liveness.
mod builtins;

use std::time::Instant;

use brush_core::{ExecutionParameters, Shell, SourceInfo};
use wstd::http::body::Body;
use wstd::http::{Error, Request, Response, StatusCode};

/// Where the shell's output is captured: brush writes to WASI stdout, which the
/// wasmCloud host keeps for itself, so the script runs redirected to a file.
const OUT: &str = ".molecule-out";

fn param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    query.split('&').find_map(|pair| {
        let (k, v) = pair.split_once('=')?;
        (k == key).then_some(v)
    })
}

fn run(script: &str, cwd: &str) -> (i32, String, u128, u128) {
    let started = Instant::now();
    // WASI has no real chdir; wasi-libc emulates one, and conch's builtins
    // resolve relative paths against it rather than brush's tracked cwd.
    let _ = std::env::set_current_dir(cwd);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    runtime.block_on(async {
        let mut set = brush_builtins::default_builtins(brush_builtins::BuiltinSet::BashMode);
        builtins::register_builtins(&mut set);
        let mut shell = Shell::builder().builtins(set).build().await.expect("shell");
        let built = started.elapsed().as_millis();
        // Shell-level redirection (`exec >`, group redirects) needs dup2, which
        // WASI lacks, so fds 1 and 2 are pointed at the output file through
        // brush's own open-file table: two append handles (no try_clone on WASI).
        let out_path = format!("{cwd}/{OUT}");
        let _ = std::fs::write(&out_path, "");
        let append = || std::fs::OpenOptions::new().append(true).open(&out_path);
        let mut params = ExecutionParameters::default();
        if let (Ok(out), Ok(err)) = (append(), append()) {
            params.set_fd(1, out.into());
            params.set_fd(2, err.into());
        }
        let wrapped = format!("cd {cwd} || exit 97\n{script}\n");
        let exit = match shell
            .run_string(wrapped, &SourceInfo::default(), &params)
            .await
        {
            Ok(result) => i32::from(u8::from(result.exit_code)),
            Err(e) => {
                let _ = std::fs::write(format!("{cwd}/{OUT}"), format!("shell error: {e}\n"));
                98
            }
        };
        let output = std::fs::read_to_string(format!("{cwd}/{OUT}")).unwrap_or_default();
        let _ = std::fs::remove_file(format!("{cwd}/{OUT}"));
        (exit, output, built, started.elapsed().as_millis())
    })
}

#[wstd::http_server]
async fn main(request: Request<Body>) -> Result<Response<Body>, Error> {
    let path = request.uri().path().to_owned();
    let query = request.uri().query().unwrap_or("").to_owned();
    match path.as_str() {
        "/ping" => Ok(Response::new("pong\n".into())),
        "/diag" => {
            let mut report = String::new();
            let list = |dir: &str| match std::fs::read_dir(dir) {
                Ok(entries) => format!(
                    "ok {:?}",
                    entries
                        .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
                        .collect::<Vec<_>>()
                ),
                Err(e) => format!("err {e}"),
            };
            report.push_str(&format!("read_dir / : {}\n", list("/")));
            report.push_str(&format!("read_dir /work : {}\n", list("/work")));
            report.push_str(&format!("write /work/.diag : {:?}\n", std::fs::write("/work/.diag", "x")));
            report.push_str(&format!(
                "append open /work/.diag : {:?}\n",
                std::fs::OpenOptions::new().append(true).open("/work/.diag").map(|_| ())
            ));
            report.push_str(&format!("read /work/.diag : {:?}\n", std::fs::read_to_string("/work/.diag")));
            report.push_str(&format!("cwd : {:?}\n", std::env::current_dir()));
            Ok(Response::new(report.into()))
        }
        "/exec" => {
            let cwd = param(&query, "cwd").unwrap_or("/work").to_owned();
            let script = request.into_body().str_contents().await?.to_owned();
            let (exit, output, built_ms, total_ms) = run(&script, &cwd);
            let body = format!("{output}--\nexit={exit} shell_build_ms={built_ms} total_ms={total_ms}\n");
            Ok(Response::new(body.into()))
        }
        _ => Ok(Response::builder()
            .status(StatusCode::NOT_FOUND)
            .body("not found\n".into())?),
    }
}
