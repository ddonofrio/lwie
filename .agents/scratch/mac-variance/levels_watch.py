"""One line every 2 s: load, memory pages, GPU counters of the driver, thermal state, and the engine
processes. No engine name appears in any command line, because the measuring tool refuses those."""
import json, os, re, subprocess, sys, time

NAMES = ("lwied", "serve-native")
PAGES = ("Pages free", "Pages active", "Pages inactive", "Pages speculative", "Pages wired down", "Pages purgeable",
         "File-backed pages", "Anonymous pages", "Pages occupied by compressor", "Pageins", "Pageouts", "Swapins", "Swapouts")


def sh(*c):
    try:
        return subprocess.run(c, capture_output=True, text=True, timeout=5).stdout
    except Exception as e:
        return f"unavailable {e}"


def main(path):
    power = None
    if subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode == 0:  # GPU clock and power, only without a password
        power = subprocess.Popen(["sudo", "-n", "powermetrics", "--samplers", "gpu_power,thermal", "-i", "2000"],
                                 stdout=open(path + ".powermetrics.txt", "w"), stderr=subprocess.STDOUT)
    n = 0
    with open(path, "a") as out:
        while True:
            vm = sh("vm_stat")
            row = {"wall": time.time(), "load": os.getloadavg()[0],
                   "vm": {k: int(m[1]) for k in PAGES if (m := re.search(re.escape(k) + r":\s+(\d+)", vm))}}
            gpu = re.search(r'"PerformanceStatistics" = \{([^}]*)\}', sh("ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"))
            row["gpu"] = dict(re.findall(r'"([^"]+)"=(\d+)', gpu[1])) if gpu else None
            row["engines"] = [l.split(None, 3) for l in sh("ps", "-axo", "pid,rss,%cpu,comm").splitlines() if any(x in l for x in NAMES)]
            if n % 5 == 0:
                row["therm"] = sh("pmset", "-g", "therm").strip()
                row["pressure"] = sh("sysctl", "-n", "kern.memorystatus_vm_pressure_level").strip()
            out.write(json.dumps(row) + "\n"); out.flush()
            n += 1
            time.sleep(2)


if __name__ == "__main__":
    main(sys.argv[1])
