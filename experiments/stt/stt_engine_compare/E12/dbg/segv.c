#define _GNU_SOURCE
#include <execinfo.h>
#include <signal.h>
#include <stdio.h>
#include <unistd.h>
#include <dlfcn.h>
static void h(int s){ void*b[64]; int n=backtrace(b,64); fprintf(stderr,"SEGV backtrace:\n");
 for(int i=0;i<n;i++){ Dl_info d; if(dladdr(b[i],&d)&&d.dli_fname) fprintf(stderr,"%s +0x%lx %s\n",d.dli_fname,(unsigned long)((char*)b[i]-(char*)d.dli_fbase), d.dli_sname?d.dli_sname:"?"); else fprintf(stderr,"%p\n",b[i]); }
 _exit(139);}
__attribute__((constructor)) static void init(void){ signal(SIGSEGV,h); }
