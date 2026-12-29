//! Battery and sleep.

use std::ffi::{c_char, c_void, CStr};
use std::time::Duration;

#[link(name = "IOKit", kind = "framework")]
extern "C" {
    fn IOPSCopyPowerSourcesInfo() -> *const c_void;
    fn IOPSGetProvidingPowerSourceType(snapshot: *const c_void) -> *const c_void;
}

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFRelease(object: *const c_void);
    fn CFStringGetCString(text: *const c_void, to: *mut c_char, size: isize, code: u32) -> u8;
}

const UTF8: u32 = 0x0800_0100;

/// A Mac without a battery, or one that does not say, runs on its adapter.
pub fn on_battery() -> bool {
    let mut name = [0 as c_char; 64];
    // SAFETY: the snapshot is released once, after the string that belongs to it was copied
    // into `name`, whose size goes with it.
    unsafe {
        let snapshot = IOPSCopyPowerSourcesInfo();
        if snapshot.is_null() {
            return false;
        }
        let source = IOPSGetProvidingPowerSourceType(snapshot);
        let copied = !source.is_null()
            && CFStringGetCString(source, name.as_mut_ptr(), name.len() as isize, UTF8) != 0;
        CFRelease(snapshot);
        copied && CStr::from_ptr(name.as_ptr()).to_bytes() == b"Battery Power"
    }
}

/// How long the Mac has slept since it started: one clock goes on in sleep and one stops.
pub fn asleep() -> Duration {
    let read = |clock| {
        let mut time = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `time` is a valid place for the answer.
        unsafe { libc::clock_gettime(clock, &mut time) };
        Duration::new(time.tv_sec as u64, time.tv_nsec as u32)
    };
    let awake = read(libc::CLOCK_UPTIME_RAW);
    read(libc::CLOCK_MONOTONIC_RAW).saturating_sub(awake)
}
