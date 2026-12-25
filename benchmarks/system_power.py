"""Logs the power of a whole Mac, and compares two arms of `speculate` by it.

    python3 system_power.py log FILE            until it is interrupted
    python3 system_power.py compare FILE CONTROL ARM REPLIES...

`log` writes a line of seconds since 1970 and watts, 20 times a second. The watts
are the key PSTR of the system's sensor controller, which a normal user may read.
They hold everything in the case, the SSD too. The M5 Pro gives a new value only
once a second, so a pair right after a pause reads too low: warm up first.

`compare` reads the lines of JSON that `speculate` prints. It pairs the two arms
within each file, prompt and visit, and gives the mean difference in percent with
95% of its error, for the energy that the system counts for the process, for the
energy of the machine and for the time. Pairs whose texts differ are an error.
"""

import ctypes
import json
import math
import statistics
import struct
import sys
import time

# The sensor follows a change late, so the start of a reply does not count.
SETTLE = 0.7


class Version(ctypes.Structure):
    _fields_ = [("major", ctypes.c_uint8), ("minor", ctypes.c_uint8), ("build", ctypes.c_uint8),
                ("reserved", ctypes.c_uint8), ("release", ctypes.c_uint16)]


class Limits(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint16), ("length", ctypes.c_uint16), ("cpu", ctypes.c_uint32),
                ("gpu", ctypes.c_uint32), ("memory", ctypes.c_uint32)]


class KeyInfo(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("type", ctypes.c_uint32), ("attributes", ctypes.c_uint8)]


class Message(ctypes.Structure):
    """The 80 bytes that the controller takes and gives."""
    _fields_ = [("key", ctypes.c_uint32), ("version", Version), ("limits", Limits), ("info", KeyInfo),
                ("result", ctypes.c_uint8), ("status", ctypes.c_uint8), ("command", ctypes.c_uint8),
                ("data", ctypes.c_uint32), ("bytes", ctypes.c_uint8 * 32)]


def fourcc(text):
    return int.from_bytes(text.encode(), "big")


class Sensors:
    READ, DESCRIBE, SELECTOR = 5, 9, 2

    def __init__(self):
        self.iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
        system = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        self.iokit.IOServiceMatching.restype = ctypes.c_void_p
        self.iokit.IOServiceMatching.argtypes = [ctypes.c_char_p]
        self.iokit.IOServiceGetMatchingService.restype = ctypes.c_uint32
        self.iokit.IOServiceGetMatchingService.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        self.iokit.IOServiceOpen.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                                             ctypes.POINTER(ctypes.c_uint32)]
        self.iokit.IOConnectCallStructMethod.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        service = self.iokit.IOServiceGetMatchingService(0, self.iokit.IOServiceMatching(b"AppleSMC"))
        if not service:
            raise OSError("This machine has no AppleSMC service")
        self.connection = ctypes.c_uint32()
        code = self.iokit.IOServiceOpen(service, ctypes.c_uint32.in_dll(system, "mach_task_self_").value, 0,
                                        ctypes.byref(self.connection))
        if code:
            raise OSError(f"AppleSMC does not open: {code & 0xffffffff:#x}")

    def call(self, message):
        answer, size = Message(), ctypes.c_size_t(ctypes.sizeof(Message))
        code = self.iokit.IOConnectCallStructMethod(self.connection, self.SELECTOR, ctypes.byref(message),
                                                    ctypes.sizeof(message), ctypes.byref(answer), ctypes.byref(size))
        if code or answer.result:
            raise OSError(f"AppleSMC refuses the read: {code & 0xffffffff:#x}, {answer.result}")
        return answer

    def number(self, key):
        info = self.call(Message(key=fourcc(key), command=self.DESCRIBE)).info
        if info.type != fourcc("flt ") or info.size != 4:
            raise OSError(f"{key} is no float")
        answer = self.call(Message(key=fourcc(key), info=info, command=self.READ))
        return struct.unpack("<f", bytes(answer.bytes[:4]))[0]


def log(path):
    sensors = Sensors()
    with open(path, "x", encoding="utf-8", buffering=1) as output:
        try:
            while True:
                output.write(f"{time.time():.3f}\t{sensors.number('PSTR'):.4f}\n")
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass


def watts(samples, began, ended):
    """The mean power of a reply, after the sensor has followed the change."""
    own = [value for at, value in samples if began + SETTLE <= at <= ended]
    if len(own) < 5:
        raise ValueError(f"The log has {len(own)} samples of the reply at {began}")
    return statistics.fmean(own)


def differences(samples, replies, control, arm):
    """For each pair the change from control to arm in percent, by figure."""
    pairs = {}
    for file, reply in replies:
        pairs.setdefault((file, reply["prompt"], reply["visit"]), {})[reply["arm"]] = reply
    result = {"process energy": [], "machine energy": [], "time": []}
    for place, own in pairs.items():
        if set(own) != {control, arm}:
            raise ValueError(f"{place} has the arms {sorted(own)}")
        if own[control]["reply"] != own[arm]["reply"]:
            raise ValueError(f"The texts of {place} differ")

        def figures(reply):
            length = reply["ended"] - reply["began"]
            return reply["joules"], watts(samples, reply["began"], reply["ended"]) * length, length
        for name, before, after in zip(result, figures(own[control]), figures(own[arm])):
            result[name].append(100.0 * (after / before - 1.0))
    return result


def interval(values):
    return statistics.fmean(values), 1.96 * statistics.stdev(values) / math.sqrt(len(values))


def compare(path, control, arm, files):
    with open(path, encoding="utf-8") as lines:
        samples = [tuple(map(float, line.split())) for line in lines]
    replies = []
    for file in files:
        with open(file, encoding="utf-8") as lines:
            replies.extend((file, json.loads(line)) for line in lines if line.startswith("{"))
    print("| Figure | Pairs | Change | 95% of its error |\n| --- | ---: | ---: | ---: |")
    for name, values in differences(samples, replies, control, arm).items():
        mean, error = interval(values)
        print(f"| {name} | {len(values)} | {mean:+.2f}% | {error:.2f}% |")


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if len(arguments) == 2 and arguments[0] == "log":
        log(arguments[1])
    elif len(arguments) > 4 and arguments[0] == "compare":
        compare(*arguments[1:4], arguments[4:])
    else:
        sys.exit(__doc__)
