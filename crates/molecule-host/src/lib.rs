pub mod hooks;
pub mod limits;
pub mod registry;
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
