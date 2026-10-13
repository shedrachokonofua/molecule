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
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    runtime.block_on(async {
        let mut set = brush_builtins::default_builtins(brush_builtins::BuiltinSet::BashMode);
        builtins::register_builtins(&mut set);
        let mut shell = Shell::builder().builtins(set).build().await.expect("shell");
        let built = started.elapsed().as_millis();
        let wrapped = format!("cd {cwd} || exit 97\n{{\n{script}\n}} > {cwd}/{OUT} 2>&1\n");
        let params = ExecutionParameters::default();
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
