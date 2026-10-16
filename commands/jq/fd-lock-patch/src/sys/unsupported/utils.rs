use std::io;
use std::os::raw::c_int;

// Nothing on this target calls flock(2); the helper stays so this module mirrors the unix backend.
pub(crate) fn syscall(int: c_int) -> io::Result<()> {
    match int {
        0 => Ok(()),
        _ => Err(io::Error::last_os_error()),
    }
}
