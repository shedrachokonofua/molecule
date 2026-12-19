use std::path::{Path, PathBuf};
use wit_parser::{Handle, Resolve, Type, TypeDefKind, WorldItem, WorldKey};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn test_wit_contract() {
    let root = repo_root();
    let wit_dir = root.join("wit");

    let mut resolve = Resolve::new();
    let (root_pkg_id, _) = resolve
        .push_dir(&wit_dir)
        .expect("failed to push wit directory");

    let root_pkg = &resolve.packages[root_pkg_id];
    assert_eq!(root_pkg.name.namespace, "molecule");
    assert_eq!(root_pkg.name.name, "agent");
    assert_eq!(
        root_pkg.name.version.as_ref().map(|v| v.to_string()),
        Some("0.1.0".to_string())
    );

    // 1. Assert required packages exist
    let required_packages = [
        ("molecule", "agent", Some("0.1.0")),
        ("molecule", "model", Some("0.1.0")),
        ("molecule", "process", Some("0.1.0")),
        ("molecule", "tools", Some("0.1.0")),
        ("molecule", "policy", Some("0.1.0")),
        ("molecule", "git", Some("0.1.0")),
        ("molecule", "workspace", Some("0.1.0")),
        ("wasi", "cli", None),
        ("wasi", "io", None),
        ("wasi", "clocks", None),
        ("wasi", "filesystem", None),
        ("wasi", "random", None),
        ("wasi", "sockets", None),
    ];

    for (ns, name, ver) in required_packages {
        let found = resolve.packages.iter().any(|(_, pkg)| {
            pkg.name.namespace == ns
                && pkg.name.name == name
                && match ver {
                    Some(v) => {
                        pkg.name.version.as_ref().map(|x| x.to_string()) == Some(v.to_string())
                    }
                    None => true,
                }
        });
        assert!(
            found,
            "package {}:{} (version {:?}) not found",
            ns, name, ver
        );
    }

    // 2. Assert required interfaces exist
    let required_interfaces = [
        ("molecule", "model", "types"),
        ("molecule", "model", "chat"),
        ("molecule", "process", "spawn"),
        ("molecule", "tools", "call"),
        ("molecule", "policy", "check"),
        ("molecule", "git", "remote"),
        ("molecule", "workspace", "remote"),
        ("molecule", "agent", "types"),
        ("molecule", "agent", "run"),
        ("molecule", "agent", "control"),
        ("molecule", "agent", "events"),
        ("molecule", "agent", "spawn"),
        ("molecule", "agent", "jobs"),
        ("molecule", "agent", "blobs"),
    ];

    for (ns, pkg_name, iface_name) in required_interfaces {
        let found = resolve.interfaces.iter().any(|(_, iface)| {
            if let (Some(name), Some(pkg_id)) = (iface.name.as_deref(), iface.package) {
                let pkg = &resolve.packages[pkg_id];
                name == iface_name && pkg.name.namespace == ns && pkg.name.name == pkg_name
            } else {
                false
            }
        });
        assert!(
            found,
            "interface {} in {}:{} not found",
            iface_name, ns, pkg_name
        );
    }

    // 3. Assert required worlds exist in molecule:agent
    let required_worlds = ["agent", "command", "git-command", "bash"];
    for world_name in required_worlds {
        assert!(
            root_pkg.worlds.contains_key(world_name),
            "world {} not found in molecule:agent",
            world_name
        );
    }

    // 4. Assert complete returns completion-stream
    let chat_iface_id = resolve
        .interfaces
        .iter()
        .find_map(|(id, iface)| {
            if let (Some(name), Some(pkg_id)) = (iface.name.as_deref(), iface.package) {
                let pkg = &resolve.packages[pkg_id];
                if name == "chat" && pkg.name.namespace == "molecule" && pkg.name.name == "model" {
                    return Some(id);
                }
            }
            None
        })
        .expect("molecule:model/chat interface not found");

    let chat_iface = &resolve.interfaces[chat_iface_id];
    let complete_fn = chat_iface
        .functions
        .get("complete")
        .expect("complete function not found in molecule:model/chat");

    let res_ty = complete_fn
        .result
        .expect("complete function must have a return type");

    match res_ty {
        Type::Id(type_id) => {
            let type_def = &resolve.types[type_id];
            match &type_def.kind {
                TypeDefKind::Result(res) => {
                    let ok_ty = res.ok.expect("complete result must have ok type");
                    match ok_ty {
                        Type::Id(ok_id) => {
                            let ok_def = &resolve.types[ok_id];
                            let res_def = match &ok_def.kind {
                                TypeDefKind::Handle(Handle::Own(res_id)) => &resolve.types[*res_id],
                                TypeDefKind::Resource => ok_def,
                                other => panic!("expected Handle or Resource, got {:?}", other),
                            };
                            assert_eq!(
                                res_def.name.as_deref(),
                                Some("completion-stream"),
                                "complete must return result<completion-stream, ...>"
                            );
                            assert!(
                                matches!(res_def.kind, TypeDefKind::Resource),
                                "completion-stream must be a resource"
                            );
                        }
                        other => panic!("expected ok type to be a Type::Id, got {:?}", other),
                    }
                }
                other => panic!(
                    "expected complete return type to be Result, got {:?}",
                    other
                ),
            }
        }
        other => panic!(
            "expected complete return type to be Type::Id, got {:?}",
            other
        ),
    }

    // 5. Assert limits has spawn-depth-remaining
    let agent_types_iface_id = resolve
        .interfaces
        .iter()
        .find_map(|(id, iface)| {
            if let (Some(name), Some(pkg_id)) = (iface.name.as_deref(), iface.package) {
                let pkg = &resolve.packages[pkg_id];
                if name == "types" && pkg.name.namespace == "molecule" && pkg.name.name == "agent" {
                    return Some(id);
                }
            }
            None
        })
        .expect("molecule:agent/types interface not found");

    let agent_types_iface = &resolve.interfaces[agent_types_iface_id];
    let limits_type_id = *agent_types_iface
        .types
        .get("limits")
        .expect("limits type not found in molecule:agent/types");

    let limits_def = &resolve.types[limits_type_id];
    match &limits_def.kind {
        TypeDefKind::Record(record) => {
            let has_field = record
                .fields
                .iter()
                .any(|f| f.name == "spawn-depth-remaining");
            assert!(
                has_field,
                "limits record does not have spawn-depth-remaining field"
            );
        }
        other => panic!("limits is not a record: {:?}", other),
    }

    // 6. Assert no elaborated world imports wasi:sockets or wasi:http
    for (world_name, &world_id) in &root_pkg.worlds {
        let world = &resolve.worlds[world_id];
        for (key, item) in &world.imports {
            match key {
                WorldKey::Name(n) => {
                    assert!(
                        !n.contains("sockets"),
                        "world {} imports {} which references sockets",
                        world_name,
                        n
                    );
                    assert!(
                        !n.contains("http"),
                        "world {} imports {} which references http",
                        world_name,
                        n
                    );
                }
                WorldKey::Interface(id) => {
                    let iface = &resolve.interfaces[*id];
                    if let Some(pkg_id) = iface.package {
                        let pkg = &resolve.packages[pkg_id];
                        assert_ne!(
                            pkg.name.name, "sockets",
                            "world {} imports interface {:?} from package wasi:sockets",
                            world_name, iface.name
                        );
                        assert_ne!(
                            pkg.name.name, "http",
                            "world {} imports interface {:?} from package wasi:http",
                            world_name, iface.name
                        );
                    }
                }
            }
            if let WorldItem::Interface { id, .. } = item {
                let iface = &resolve.interfaces[*id];
                if let Some(pkg_id) = iface.package {
                    let pkg = &resolve.packages[pkg_id];
                    assert_ne!(
                        pkg.name.name, "sockets",
                        "world {} imports interface {:?} from package wasi:sockets",
                        world_name, iface.name
                    );
                    assert_ne!(
                        pkg.name.name, "http",
                        "world {} imports interface {:?} from package wasi:http",
                        world_name, iface.name
                    );
                }
            }
        }
    }
}
