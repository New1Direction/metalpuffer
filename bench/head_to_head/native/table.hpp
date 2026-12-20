#pragma once
#include <cstdlib>
#include <cstdio>
constexpr size_t H2H_BYTES = 15u << 23;
static void h2h_load_math(void* dest) {
    const char* file = std::getenv("H2H_LIBM");
    FILE* f = file ? fopen(file,"rb") : nullptr;
    if (!f || fread(dest,1,H2H_BYTES,f)!=H2H_BYTES || fgetc(f)!=EOF) {
        std::fprintf(stderr,"missing or incomplete H2H_LIBM table\n");
        std::exit(4);
    }
    fclose(f);
}
