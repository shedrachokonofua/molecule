//! Stateless smart transport: each action owns a fresh host connection.
//! First read requests an advertisement; writes followed by reads form one POST.

use git2::transport::{Service, SmartSubtransport, SmartSubtransportStream, Transport};
use git2::{Error, ErrorClass, ErrorCode};
use std::io::{self, Read, Write};

wit_bindgen::generate!({
    inline: r#"
        package molecule:git-imports@0.1.0;
        world git-imports {
            import molecule:git/remote@0.1.0;
        }
    "#,
    world: "git-imports",
    path: "../../wit",
    generate_all,
});

use self::molecule::git::remote::{self, Connection, Service as RemoteService};

struct Subtransport;

struct Stream {
    connection: Connection,
    pending: Vec<u8>,
    offset: usize,
    done: bool,
}

impl SmartSubtransport for Subtransport {
    fn action(
        &self,
        url: &str,
        action: Service,
    ) -> Result<Box<dyn SmartSubtransportStream>, Error> {
        let service = match action {
            Service::UploadPackLs | Service::UploadPack => RemoteService::UploadPack,
            Service::ReceivePackLs | Service::ReceivePack => RemoteService::ReceivePack,
        };
        let connection = remote::connect(url, service)
            .map_err(|message| Error::new(ErrorCode::GenericError, ErrorClass::Net, message))?;
        Ok(Box::new(Stream {
            connection,
            pending: Vec::new(),
            offset: 0,
            done: false,
        }))
    }

    fn close(&self) -> Result<(), Error> {
        Ok(())
    }
}

impl Read for Stream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        while self.offset == self.pending.len() {
            if self.done {
                return Ok(0);
            }
            match self.connection.read().map_err(io::Error::other)? {
                Some(chunk) if !chunk.is_empty() => {
                    self.pending = chunk;
                    self.offset = 0;
                }
                // A legal empty chunk carries no bytes; treat it as end of
                // stream (as the prior transport did) or read() would spin.
                _ => {
                    self.connection.finish().map_err(io::Error::other)?;
                    self.done = true;
                }
            }
        }
        let available = &self.pending[self.offset..];
        let n = available.len().min(buf.len());
        buf[..n].copy_from_slice(&available[..n]);
        self.offset += n;
        Ok(n)
    }
}

impl Write for Stream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.connection.write(buf).map_err(io::Error::other)?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if !self.done {
            // An abandoned exchange still releases host request state. Completed
            // exchanges report finish errors from read instead of hiding them here.
            let _ = self.connection.finish();
        }
    }
}

/// Called exactly once by main, before opening any repository or remote.
pub fn register() -> Result<(), Error> {
    for scheme in ["http", "https", "git"] {
        // SAFETY: single-threaded startup, before any transport is created.
        unsafe {
            git2::transport::register(scheme, |remote| {
                Transport::smart(remote, true, Subtransport)
            })?;
        }
    }
    Ok(())
}
