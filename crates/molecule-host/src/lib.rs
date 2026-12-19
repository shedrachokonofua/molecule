pub mod blobs;
pub mod hooks;
pub mod http;
pub mod jobs;
pub mod limits;
pub mod linker;
pub mod process;
pub mod registry;
pub mod remote;
pub mod routing;
pub mod run;
pub mod spawn;
pub mod testing;
pub mod workspace;

pub mod bindings {
    wasmtime::component::bindgen!({
        path: "../../wit",
        world: "molecule:agent/agent",
        imports: {
            default: async,
        },
        exports: {
            default: async,
        },
        with: {
            "wasi": wasmtime_wasi::p2::bindings,
        },
    });
}
