// Single-process, single-device timing hooks shared by the two benchmark builds.
// No clock in another process or filesystem metadata is used as a GPU timestamp.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sys/resource.h>
#include <unistd.h>
#ifdef __APPLE__
#include <libproc.h>
#endif

namespace h2h {
inline long long now() {
    timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) std::abort();
    return (long long)ts.tv_sec*1000000000LL+ts.tv_nsec;
}
inline int pipe_fd() {
    auto v = getenv("H2H_PIPE");
    return v ? atoi(v) : -1;
}
inline bool due(long it) {
    const char* list = getenv("H2H_BOUNDARIES");
    if (!list || it<=0) return false;
    while (*list) {
        char* end = nullptr;
        long x = strtol(list,&end,10);
        if (end==list) std::abort();
        if (x==it) return true;
        list=(*end==',') ? end+1 : end;
    }
    return false;
}
inline void event(char tag, long it=0) {
    const long long tick = now();
    const int fd=pipe_fd();
    if (fd<0) return;
    struct rusage usage{};
    getrusage(RUSAGE_SELF,&usage);
    long long footprint = 0;
#ifdef __APPLE__
    rusage_info_v4 info{};
    if (proc_pid_rusage(getpid(),RUSAGE_INFO_V4,(rusage_info_t*)&info)==0)
        footprint = info.ri_lifetime_max_phys_footprint;
    const long long rss=usage.ru_maxrss;
#else
    const long long rss=1024LL*usage.ru_maxrss;
#endif
    if (dprintf(fd,"%c %ld %lld %lld %lld\n",tag,it,tick,rss,footprint)<0) std::abort();
}
inline void saved(long it) {
    event('S',it);
    if (pipe_fd()<0) return;
    char reply=0;
    const char* ack=getenv("H2H_ACK");
    if (!ack || read(atoi(ack),&reply,1)!=1 || reply!='+') std::exit(73);
    event('R',it);
}
}
