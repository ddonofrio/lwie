// The Mac's fan and temperatures for steady.py, through the AppleSMC service of IOKit.
//   clang -O2 -o steady steady.c -framework IOKit
//   steady sensors   a line twice a second: CLOCK_MONOTONIC ns, hottest GPU sensor in C, fan rpm, its maximum, whether it is held, system W
//   steady fan       as root: the fan at its factory maximum
//   steady release   as root: the fan back to macOS, after a crash of the machine's owner or of this program
// `sensors` and `fan` end when their standard input closes, so they end with the program that started them. `fan` then releases it.
#include <IOKit/IOKitLib.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct { uint32_t size, type; uint8_t attributes; } Info;
typedef struct {
    uint32_t key;
    struct { uint8_t major, minor, build, reserved; uint16_t release; } version;
    struct { uint16_t version, length; uint32_t cpu, gpu, memory; } limits;
    Info info;
    uint8_t result, status, command;
    uint32_t index;
    uint8_t bytes[32];
} Message;
_Static_assert(sizeof(Message) == 80, "the service takes 80 bytes");
enum { READ = 5, WRITE = 6, AT = 8, INFO = 9, FAILED = 0x100, UNKNOWN = 0x101 };

static io_connect_t service;
static volatile sig_atomic_t stopped;

static void stop(int number) { (void)number; stopped = 1; }

static uint32_t code(const char *k) {
    return (uint32_t)(uint8_t)k[0] << 24 | (uint32_t)(uint8_t)k[1] << 16 | (uint32_t)(uint8_t)k[2] << 8 | (uint8_t)k[3];
}

static int call(Message *in, Message *out) {
    size_t size = sizeof *out;
    memset(out, 0, sizeof *out);
    return IOConnectCallStructMethod(service, 2, in, sizeof *in, out, &size) == kIOReturnSuccess ? out->result : FAILED;
}

static int transfer(uint32_t key, double *value, int write) {
    Message in = {.key = key, .command = INFO}, out;
    int error = call(&in, &out);
    if (error) return error;
    Info info = out.info;
    int real = info.type == code("flt ") && info.size == 4;
    if (!real && info.type != code("ui8 ")) return UNKNOWN;
    in = (Message){.key = key, .info.size = info.size, .command = write ? WRITE : READ};
    float number = (float)*value;
    if (write && real) memcpy(in.bytes, &number, 4);
    if (write && !real) in.bytes[0] = (uint8_t)*value;
    if ((error = call(&in, &out)) || write) return error;
    if (real) memcpy(&number, out.bytes, 4);
    *value = real ? number : out.bytes[0];
    return 0;
}

static int get(const char *key, double *value) { return transfer(code(key), value, 0); }
static int put(const char *key, double value) { return transfer(code(key), &value, 1); }

// M5 spells the key of the fan's mode in lower case.
static const char *mode(void) {
    double value;
    return get("F0md", &value) ? "F0Md" : "F0md";
}

static int release(void) {
    double value;
    int error = put(mode(), 0);
    for (int k = 0; error && k < 20; k++) { usleep(100000); error = put(mode(), 0); }
    if (!get("Ftst", &value) && value) put("Ftst", 0);
    printf("released 0x%x\n", error);
    return error != 0;
}

// Waits up to `ms` and says whether standard input has closed.
static int closed(int ms) {
    struct pollfd input = {.fd = 0, .events = POLLIN};
    char byte;
    return poll(&input, 1, ms) > 0 && read(0, &byte, 1) <= 0;
}

static int hold(void) {
    double most, value;
    if (get("F0Mx", &most) || most < 1000 || most > 12000) { fprintf(stderr, "the fan reports no maximum\n"); return 1; }
    int error = put(mode(), 1);
    if (error && !get("Ftst", &value)) {  // M3 and M4 give the fan away only after this key
        put("Ftst", 1);
        for (int k = 0; error && k < 100 && !stopped; k++) { usleep(100000); error = put(mode(), 1); }
    }
    if (error || (error = put("F0Tg", most))) { fprintf(stderr, "the fan refused 0x%x\n", error); release(); return 1; }
    printf("held %.0f\n", most);
    while (!stopped && !closed(1000))
        if (get(mode(), &value) || value != 1) { put(mode(), 1); put("F0Tg", most); printf("held again\n"); }
    return release();
}

static int sensors(void) {
    static char names[256][5];
    int count = 0;
    Message in = {.key = code("#KEY"), .info.size = 4, .command = READ}, out;
    if (call(&in, &out)) return 1;
    uint32_t keys = (uint32_t)out.bytes[0] << 24 | (uint32_t)out.bytes[1] << 16 | (uint32_t)out.bytes[2] << 8 | out.bytes[3];
    for (uint32_t k = 0; k < keys && count < 256; k++) {
        in = (Message){.command = AT, .index = k};
        if (call(&in, &out) || (out.key >> 16) != (code("Tg  ") >> 16)) continue;
        for (int b = 0; b < 4; b++) names[count][b] = (char)(out.key >> (24 - 8 * b));
        count++;
    }
    if (!count) { fprintf(stderr, "no GPU sensor\n"); return 1; }
    while (!stopped) {
        double hottest = 0, value, rpm = 0, most = 0, held = 0, watts = 0;
        for (int k = 0; k < count; k++)
            if (!get(names[k], &value) && value > hottest && value < 130) hottest = value;
        get("F0Ac", &rpm); get("F0Mx", &most); get(mode(), &held); get("PSTR", &watts);
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        printf("%lld %.1f %.0f %.0f %.0f %.1f\n", now.tv_sec * 1000000000LL + now.tv_nsec, hottest, rpm, most, held, watts);
        if (closed(500)) break;
    }
    return 0;
}

int main(int count, char **words) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    signal(SIGINT, stop); signal(SIGTERM, stop); signal(SIGHUP, stop); signal(SIGPIPE, SIG_IGN);
    io_service_t found = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSMC"));
    if (!found || IOServiceOpen(found, mach_task_self(), 0, &service)) { fprintf(stderr, "no AppleSMC\n"); return 1; }
    const char *word = count == 2 ? words[1] : "";
    if (!strcmp(word, "sensors")) return sensors();
    if (!strcmp(word, "fan")) return hold();
    if (!strcmp(word, "release")) return release();
    fprintf(stderr, "steady sensors | fan | release\n");
    return 2;
}
