//! The fans, through the AppleSMC service of IOKit. Apple documents neither its messages nor
//! its keys, so each one is checked for its type before use, and an unknown one is an error.

use lwie_fan::{Fans, Reading, Result};
use std::ffi::{c_char, c_void};
use std::mem::{size_of, zeroed};

type Port = u32;

#[link(name = "IOKit", kind = "framework")]
extern "C" {
    fn IOServiceMatching(name: *const c_char) -> *mut c_void;
    fn IOServiceGetMatchingService(main: Port, matching: *mut c_void) -> Port;
    fn IOServiceOpen(service: Port, task: Port, kind: u32, connection: *mut Port) -> i32;
    fn IOServiceClose(connection: Port) -> i32;
    fn IOObjectRelease(object: Port) -> i32;
    fn IOConnectCallStructMethod(
        connection: Port,
        selector: u32,
        input: *const c_void,
        input_size: usize,
        output: *mut c_void,
        output_size: *mut usize,
    ) -> i32;
}

extern "C" {
    static mach_task_self_: Port;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Info {
    size: u32,
    kind: u32,
    attributes: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Message {
    key: u32,
    version: [u8; 4],
    release: u16,
    gap: u16,
    limits: [u16; 2],
    powers: [u32; 3],
    info: Info,
    result: u8,
    status: u8,
    command: u8,
    index: u32,
    bytes: [u8; 32],
}

/// The size that the service takes.
const _: () = assert!(size_of::<Message>() == 80);

const READ: u8 = 5;
const WRITE: u8 = 6;
const DESCRIBE: u8 = 9;

const REAL: u32 = u32::from_be_bytes(*b"flt ");
const BYTE: u32 = u32::from_be_bytes(*b"ui8 ");

pub struct Smc {
    connection: Port,
    /// M5 writes the key of the mode in lower case.
    mode: &'static str,
    count: usize,
}

impl Smc {
    pub fn open() -> Result<Self> {
        let mut connection = 0;
        // SAFETY: the name ends in a zero, the matching dictionary goes to the call that
        // consumes it, and the service is released once.
        let error = unsafe {
            let matching = IOServiceMatching(c"AppleSMC".as_ptr());
            let service = IOServiceGetMatchingService(0, matching);
            if service == 0 {
                return Err("This Mac has no AppleSMC service".into());
            }
            let error = IOServiceOpen(service, mach_task_self_, 0, &mut connection);
            IOObjectRelease(service);
            error
        };
        if error != 0 {
            return Err(format!("AppleSMC refused the connection: {error:#x}"));
        }
        let mut own = Self {
            connection,
            mode: "md",
            count: 0,
        };
        // An error ends the program, and launchd starts it again. A guess could hide a fan
        // that an earlier helper left at its maximum.
        own.count = (own.get("FNum")? as usize).min(8);
        if own.count > 0 && own.get("F0md").is_err() {
            own.mode = "Md";
            own.mode(0)?;
        }
        Ok(own)
    }

    pub fn mode(&self, fan: usize) -> Result<f64> {
        self.get(&format!("F{fan}{}", self.mode))
    }

    pub fn speed(&self, fan: usize) -> Result<f64> {
        self.get(&format!("F{fan}Ac"))
    }

    fn call(&self, key: &str, message: &Message) -> Result<Message> {
        // SAFETY: all fields are numbers, for which zero is a value.
        let mut answer: Message = unsafe { zeroed() };
        let mut size = size_of::<Message>();
        // SAFETY: both messages have the size that goes with them and live through the call.
        let error = unsafe {
            IOConnectCallStructMethod(
                self.connection,
                2,
                (message as *const Message).cast(),
                size,
                (&mut answer as *mut Message).cast(),
                &mut size,
            )
        };
        match (error, answer.result) {
            (0, 0) => Ok(answer),
            (0, result) => Err(format!("AppleSMC refused {key}: {result:#x}")),
            (error, _) => Err(format!("AppleSMC failed at {key}: {error:#x}")),
        }
    }

    /// Reads a key, or writes `value` to it.
    fn transfer(&self, key: &str, value: Option<f64>) -> Result<f64> {
        let code = key.as_bytes().try_into().map_err(|_| "A key has 4 bytes")?;
        // SAFETY: as in `call`.
        let mut message: Message = unsafe { zeroed() };
        message.key = u32::from_be_bytes(code);
        message.command = DESCRIBE;
        let info = self.call(key, &message)?.info;
        if !matches!((info.kind, info.size), (REAL, 4) | (BYTE, 1)) {
            return Err(format!("{key} has an unknown type"));
        }
        message.info.size = info.size;
        message.command = if value.is_some() { WRITE } else { READ };
        if let Some(value) = value {
            match info.kind {
                REAL => message.bytes[..4].copy_from_slice(&(value as f32).to_ne_bytes()),
                _ => message.bytes[0] = value as u8,
            }
        }
        let bytes = self.call(key, &message)?.bytes;
        Ok(match (value, info.kind) {
            (Some(value), _) => value,
            (None, REAL) => f32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]).into(),
            (None, _) => bytes[0].into(),
        })
    }

    fn get(&self, key: &str) -> Result<f64> {
        self.transfer(key, None)
    }

    fn put(&self, key: &str, value: f64) -> Result<()> {
        self.transfer(key, Some(value)).map(drop)
    }
}

impl Fans for Smc {
    fn count(&self) -> usize {
        self.count
    }

    fn read(&mut self, fan: usize) -> Result<Reading> {
        Ok(Reading {
            // Any other number is a way in which macOS sets it.
            manual: self.mode(fan)? == 1.,
            target: self.get(&format!("F{fan}Tg"))?,
            most: self.get(&format!("F{fan}Mx"))?,
        })
    }

    fn hold(&mut self, fan: usize, most: f64) -> Result<()> {
        self.put(&format!("F{fan}{}", self.mode), 1.)?;
        self.put(&format!("F{fan}Tg"), most)
    }

    fn free(&mut self, fan: usize) -> Result<()> {
        self.put(&format!("F{fan}{}", self.mode), 0.)
    }
}

impl Drop for Smc {
    fn drop(&mut self) {
        // SAFETY: the connection is open and closed once.
        unsafe { IOServiceClose(self.connection) };
    }
}
