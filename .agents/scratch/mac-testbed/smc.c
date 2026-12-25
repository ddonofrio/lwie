// Reads the Mac's sensors, and holds the fan at its factory maximum for a limited time.
//   clang -O2 -o smc smc.c -framework IOKit -framework CoreFoundation
//   smc read                 every temperature, fan and power key, once
//   smc watch FILE           one line a second until it is stopped (no sudo)
//   sudo smc fan-max SECONDS holds the maximum, then gives the fan back to macOS, also on Ctrl-C and SIGTERM
//   sudo smc fan-auto        gives the fan back to macOS
#include <IOKit/IOKitLib.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>

typedef struct { uint8_t major, minor, build, reserved; uint16_t release; } Version;
typedef struct { uint16_t version, length; uint32_t cpu, gpu, mem; } Limits;
typedef struct { uint32_t size, type; uint8_t attributes; } Info;
typedef struct { uint32_t key; Version version; Limits limits; Info info; uint8_t result, status, command; uint32_t index; uint8_t bytes[32]; } Message;
_Static_assert(sizeof(Message) == 80, "the driver takes 80 bytes");
enum { READ = 5, WRITE = 6, AT = 8, INFO = 9 };

static io_connect_t link_;
static volatile sig_atomic_t stopped;
static void stop(int s) { (void)s; stopped = 1; }
static uint32_t code(const char *k) { return (uint32_t)(uint8_t)k[0] << 24 | (uint8_t)k[1] << 16 | (uint8_t)k[2] << 8 | (uint8_t)k[3]; }

static int call(Message *in, Message *out) {
    size_t size = sizeof *out;
    memset(out, 0, sizeof *out);
    if (IOConnectCallStructMethod(link_, 2, in, sizeof *in, out, &size) != kIOReturnSuccess) return 0x100;
    return out->result;
}
static int info(uint32_t key, Info *found) {
    Message in = {.key = key, .command = INFO}, out;
    int r = call(&in, &out);
    *found = out.info;
    return r;
}
static int get(uint32_t key, double *value) {
    Info i;
    int r = info(key, &i);
    if (r) return r;
    Message in = {.key = key, .info.size = i.size, .command = READ}, out;
    if ((r = call(&in, &out))) return r;
    float f;
    if (i.type == code("flt ") && i.size == 4) { memcpy(&f, out.bytes, 4); *value = f; }
    else if (i.type == code("ui8 ") || i.type == code("flag") || i.type == code("si8 ")) *value = out.bytes[0];
    else return 0x101;
    return 0;
}
static int put(uint32_t key, double value) {
    Info i;
    int r = info(key, &i);
    if (r) return r;
    Message in = {.key = key, .info.size = i.size, .command = WRITE}, out;
    float f = (float)value;
    if (i.type == code("flt ") && i.size == 4) memcpy(in.bytes, &f, 4);
    else if (i.size == 1) in.bytes[0] = (uint8_t)value;
    else return 0x101;
    return call(&in, &out);
}
static double now(void) { struct timeval t; gettimeofday(&t, NULL); return t.tv_sec + t.tv_usec / 1e6; }

static char names[600][5];
static int list(void) {
    Message in = {.key = code("#KEY"), .info.size = 4, .command = READ}, out;
    if (call(&in, &out)) return 0;
    uint32_t all = (uint32_t)out.bytes[0] << 24 | out.bytes[1] << 16 | out.bytes[2] << 8 | out.bytes[3];
    int n = 0;
    for (uint32_t k = 0; k < all && n < 600; k++) {
        Message at = {.command = AT, .index = k};
        if (call(&at, &out)) continue;
        char name[5] = {out.key >> 24, out.key >> 16, out.key >> 8, out.key, 0};
        double v;
        int fan = name[0] == 'F' && name[1] == '0', power = !strcmp(name, "PSTR") || !strcmp(name, "Ftst");
        if (!(fan || power || name[0] == 'T') || get(out.key, &v)) continue;
        if (name[0] == 'T' && !(v > 5 && v < 130)) continue;
        strcpy(names[n++], name);
    }
    return n;
}
static uint32_t mode(void) { Info i; return info(code("F0md"), &i) ? code("F0Md") : code("F0md"); }

static int automatic(void) {
    int a = 1, b = 0;
    double v;
    for (int k = 0; k < 20 && a; k++) { a = put(mode(), 0); if (a) usleep(100000); }
    if (!get(code("Ftst"), &v) && v) b = put(code("Ftst"), 0);
    printf("automatic: mode write 0x%x, unlock write 0x%x\n", a, b);
    return a || b;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSMC"));
    if (!service || IOServiceOpen(service, mach_task_self(), 0, &link_)) { fprintf(stderr, "no AppleSMC\n"); return 1; }
    signal(SIGINT, stop); signal(SIGTERM, stop); signal(SIGHUP, stop);
    double v;
    if (argc == 2 && !strcmp(argv[1], "read")) {
        for (int k = 0, n = list(); k < n; k++) if (!get(code(names[k]), &v)) printf("%s %.2f\n", names[k], v);
        return 0;
    }
    if (argc == 3 && !strcmp(argv[1], "watch")) {
        FILE *f = fopen(argv[2], "w");
        int n = list();
        if (!f || !n) return 1;
        fprintf(f, "wall");
        for (int k = 0; k < n; k++) fprintf(f, "\t%s", names[k]);
        fprintf(f, "\n");
        while (!stopped) {
            fprintf(f, "%.3f", now());
            for (int k = 0; k < n; k++) get(code(names[k]), &v) ? fprintf(f, "\t") : fprintf(f, "\t%.2f", v);
            fprintf(f, "\n"); fflush(f);
            sleep(1);
        }
        return 0;
    }
    if (argc == 2 && !strcmp(argv[1], "fan-auto")) return automatic();
    if (argc == 3 && !strcmp(argv[1], "fan-max")) {
        double end = now() + atof(argv[2]), most;
        if (geteuid()) { fprintf(stderr, "needs sudo\n"); return 1; }
        if (get(code("F0Mx"), &most) || most < 1000 || most > 12000) { fprintf(stderr, "no maximum\n"); return 1; }
        int r = put(mode(), 1), unlocked = 0;
        for (int k = 0; r && k < 100 && !stopped; k++) {
            if (!unlocked && !get(code("Ftst"), &v)) { printf("unlock 0x%x\n", put(code("Ftst"), 1)); unlocked = 1; }
            usleep(100000);
            r = put(mode(), 1);
        }
        if (r) { printf("manual mode refused 0x%x\n", r); automatic(); return 1; }
        printf("%.3f target %.0f: 0x%x\n", now(), most, put(code("F0Tg"), most));
        for (int k = 0; !stopped && now() < end; k++) {
            if (get(mode(), &v) || v != 1) { put(mode(), 1); put(code("F0Tg"), most); printf("%.3f macOS had taken the fan back\n", now()); }
            if (k % 10 == 0 && !get(code("F0Ac"), &v)) printf("%.3f rpm %.0f\n", now(), v);
            sleep(1);
        }
        return automatic();
    }
    fprintf(stderr, "smc read | watch FILE | fan-max SECONDS | fan-auto\n");
    return 2;
}
