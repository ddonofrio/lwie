//! Which program is at the other end of a connection.

use super::install::Allowed;
use lwie_fan::Result;
use std::ffi::{c_char, c_void, CString};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::ptr::null;

type Object = *const c_void;

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFRelease(object: Object);
    fn CFDataCreate(allocator: Object, bytes: *const u8, count: isize) -> Object;
    fn CFDictionaryCreate(
        allocator: Object,
        keys: *const Object,
        values: *const Object,
        count: isize,
        key_calls: Object,
        value_calls: Object,
    ) -> Object;
    fn CFStringCreateWithCString(allocator: Object, text: *const c_char, code: u32) -> Object;
    fn CFStringGetCString(text: Object, to: *mut c_char, size: isize, code: u32) -> u8;
    fn CFURLCreateFromFileSystemRepresentation(
        allocator: Object,
        bytes: *const u8,
        count: isize,
        directory: u8,
    ) -> Object;
    static kCFTypeDictionaryKeyCallBacks: c_void;
    static kCFTypeDictionaryValueCallBacks: c_void;
}

#[link(name = "Security", kind = "framework")]
extern "C" {
    static kSecGuestAttributeAudit: Object;
    fn SecCodeCopyGuestWithAttributes(
        host: Object,
        attributes: Object,
        flags: u32,
        guest: *mut Object,
    ) -> i32;
    fn SecCodeCheckValidity(code: Object, flags: u32, requirement: Object) -> i32;
    fn SecRequirementCreateWithString(text: Object, flags: u32, made: *mut Object) -> i32;
    fn SecRequirementCopyString(requirement: Object, flags: u32, text: *mut Object) -> i32;
    fn SecStaticCodeCreateWithPath(path: Object, flags: u32, made: *mut Object) -> i32;
    fn SecStaticCodeCheckValidity(code: Object, flags: u32, requirement: Object) -> i32;
    fn SecCodeCopyDesignatedRequirement(code: Object, flags: u32, made: *mut Object) -> i32;
}

const UTF8: u32 = 0x0800_0100;
/// Of `sys/un.h`: the audit token of the process that connected.
const SOL_LOCAL: i32 = 0;
const LOCAL_PEERTOKEN: i32 = 6;

/// An object that is released with its owner.
struct Owned(Object);

impl Owned {
    fn new(object: Object) -> Result<Self> {
        match object.is_null() {
            true => Err("macOS returned no object".into()),
            false => Ok(Self(object)),
        }
    }

    /// The object that `make` leaves behind, or its error.
    fn made(what: &str, make: impl FnOnce(*mut Object) -> i32) -> Result<Self> {
        let mut object = null();
        match make(&mut object) {
            0 => Self::new(object),
            error => Err(format!("{what}: error {error}")),
        }
    }

    fn text(text: &str) -> Result<Self> {
        let text = CString::new(text).map_err(|e| e.to_string())?;
        // SAFETY: the text ends in a zero and is copied.
        Self::new(unsafe { CFStringCreateWithCString(null(), text.as_ptr(), UTF8) })
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: `new` took over one reference, which ends here.
        unsafe { CFRelease(self.0) };
    }
}

/// Accepts the program that the installation named, run by the user who installed it.
pub fn check(client: &UnixStream, allowed: &Allowed) -> Result<()> {
    let (mut user, mut group) = (u32::MAX, u32::MAX);
    // SAFETY: both places are valid and the socket is open.
    if unsafe { libc::getpeereid(client.as_raw_fd(), &mut user, &mut group) } != 0
        || user != allowed.user
    {
        return Err("Another user asks for the fan".into());
    }
    let mut token = [0u8; 32];
    let mut size = token.len() as libc::socklen_t;
    // SAFETY: the buffer has the size of an audit token, which goes with it.
    let error = unsafe {
        libc::getsockopt(
            client.as_raw_fd(),
            SOL_LOCAL,
            LOCAL_PEERTOKEN,
            token.as_mut_ptr().cast(),
            &mut size,
        )
    };
    if error != 0 || size as usize != token.len() {
        return Err("macOS does not say which program asks".into());
    }
    // SAFETY: every object lives until the end of its call, and `Owned` releases it once.
    let error = unsafe {
        let token = Owned::new(CFDataCreate(null(), token.as_ptr(), token.len() as isize))?;
        let attributes = Owned::new(CFDictionaryCreate(
            null(),
            &kSecGuestAttributeAudit,
            &token.0,
            1,
            &raw const kCFTypeDictionaryKeyCallBacks,
            &raw const kCFTypeDictionaryValueCallBacks,
        ))?;
        let code = Owned::made("The program is unknown", |made| {
            SecCodeCopyGuestWithAttributes(null(), attributes.0, 0, made)
        })?;
        let text = Owned::text(&allowed.program)?;
        let program = Owned::made("The installation is damaged", |made| {
            SecRequirementCreateWithString(text.0, 0, made)
        })?;
        SecCodeCheckValidity(code.0, 0, program.0)
    };
    match error {
        0 => Ok(()),
        _ => Err("The fan helper does not know this lwied. Install it again for this one".into()),
    }
}

/// What identifies the program at `path`: its signer, or this very build if it has none.
pub fn identity(path: &Path) -> Result<String> {
    let bytes = path.as_os_str().as_bytes();
    // SAFETY: as in `check`. The buffer goes with its size.
    unsafe {
        let count = bytes.len() as isize;
        let url = CFURLCreateFromFileSystemRepresentation(null(), bytes.as_ptr(), count, 0);
        let url = Owned::new(url)?;
        let code = Owned::made("The program has no signature", |made| {
            SecStaticCodeCreateWithPath(url.0, 0, made)
        })?;
        match SecStaticCodeCheckValidity(code.0, 0, null()) {
            0 => (),
            error => return Err(format!("The signature of the program is broken: {error}")),
        }
        let own = Owned::made("The program has no identity", |made| {
            SecCodeCopyDesignatedRequirement(code.0, 0, made)
        })?;
        let text = Owned::made("The program has no identity", |made| {
            SecRequirementCopyString(own.0, 0, made)
        })?;
        let mut buffer = vec![0u8; 4096];
        if CFStringGetCString(text.0, buffer.as_mut_ptr().cast(), 4096, UTF8) == 0 {
            return Err("The identity of the program is too long".into());
        }
        buffer.truncate(buffer.iter().position(|&byte| byte == 0).unwrap_or(0));
        String::from_utf8(buffer).map_err(|e| e.to_string())
    }
}
