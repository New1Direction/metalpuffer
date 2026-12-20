// Read-only AppleSMC PSTR telemetry. No writes, fan control or privileges.
// PSTR is an undocumented on-machine sensor, not an external AC meter.
#import <Foundation/Foundation.h>
#include <IOKit/IOKitLib.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unistd.h>
#include <time.h>

struct Message {
    uint32_t key;
    uint8_t version[6];
    uint16_t reserved;
    uint8_t limits[16];
    uint32_t size, type;
    uint8_t attrs, info_pad[3];
    uint8_t result, state, operation, pad;
    uint32_t word;
    uint8_t bytes[32];
};
static_assert(sizeof(Message)==80);
static bool read_smc(io_connect_t device, Message& in, Message& out) {
    size_t len=sizeof(out);
    auto rc=IOConnectCallStructMethod(device,2,&in,sizeof(in),&out,&len);
    return rc == KERN_SUCCESS && len == sizeof(out) && !out.result;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        io_service_t smc = IOServiceGetMatchingService(kIOMainPortDefault,IOServiceMatching("AppleSMC"));
        if (!smc) return 2;
        io_connect_t device=0;
        int rc=IOServiceOpen(smc,mach_task_self(),0,&device);
        IOObjectRelease(smc);
        if (rc) return 3;
        Message in{}, info{};
        in.key=0x50535452; // PSTR
        in.operation=9; // read metadata
        if (!read_smc(device,in,info) || info.size!=4 || info.type!=0x666c7420) {
            fprintf(stderr,"PSTR missing or incompatible: %u %08x\n",info.size,info.type);
            IOServiceClose(device);
            return 4;
        }
        in.size=info.size;
        in.operation=5; // read bytes
        int count = argc>1 ? atoi(argv[1]) : 0;
        puts("monotonic_ns,system_sensor_w,thermal_state");
        for (int i=0; !count || i<count; ++i) {
            @autoreleasepool {
                Message out{};
                auto a=clock_gettime_nsec_np(CLOCK_MONOTONIC);
                if (!read_smc(device,in,out)) return 5;
                auto b=clock_gettime_nsec_np(CLOCK_MONOTONIC);
                float watts;
                memcpy(&watts,out.bytes,sizeof(watts));
                if (!std::isfinite(watts) || watts <= 0 || watts>300) return 6;
                printf("%llu,%.9g,%ld\n",(unsigned long long)((a+b)/2),watts,
                       (long)[NSProcessInfo processInfo].thermalState);
                fflush(stdout);
            }
            usleep(100000);
        }
        IOServiceClose(device);
    }
}
