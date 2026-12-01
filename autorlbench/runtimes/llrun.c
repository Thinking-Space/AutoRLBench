/*
 * llrun — fail-closed Landlock filesystem launcher for external agents.
 *
 * Confines a process and all children to a fixed set of paths using raw
 * syscalls (Landlock ABI >= 1, upstream kernel >= 5.13), with seccomp guarding
 * truncate operations on older ABIs. No mount / namespace /
 * capability needed. Compile on the devspace:
 *
 *   gcc -O2 -o /usr/local/bin/llrun llrun.c
 *
 * Usage: llrun [--ro PATH]... [--rw PATH]... -- cmd [args...]
 * Hard-coded: RO /usr /lib /lib64 /bin /sbin /etc /opt /sys /run;
 * RW common terminal/random/GPU devices, temporary dirs and /proc/driver/nvidia.
 * PID metadata, including /proc/self/mountinfo, is never readable; /proc/self/maps
 * is the one exception (Bun-based CLIs abort without it, 2026-12-01).
 * Missing paths in --ro/--rw are skipped silently.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <errno.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <sys/sysmacros.h>
#include <glob.h>
#include <stddef.h>
#include <dirent.h>
#include <stdlib.h>
#include <limits.h>
#include <sys/socket.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <linux/types.h>
#include <linux/sched.h>
#include <linux/magic.h>

#ifndef PIPEFS_MAGIC
#define PIPEFS_MAGIC 0x50495045
#endif

#if defined(__x86_64__)
#define AGENT_AUDIT_ARCH AUDIT_ARCH_X86_64
#elif defined(__aarch64__)
#define AGENT_AUDIT_ARCH AUDIT_ARCH_AARCH64
#else
#error "llrun supports only Linux x86_64 and aarch64"
#endif

/* The syscall number is identical on the two supported architectures. */
#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#endif
#ifndef __NR_openat2
#define __NR_openat2 437
#endif
#ifndef __NR_clone3
#define __NR_clone3 435
#endif
#ifndef __NR_close_range
#define __NR_close_range 436
#endif

#define NR_create   444
#define NR_add      445
#define NR_restrict 446
#define RULE_PATH_BENEATH 1
#define CREATE_RULESET_VERSION 1

struct ruleset_attr { __u64 handled_access_fs; };
struct pb_attr { __u64 allowed_access; __s32 parent_fd; } __attribute__((packed));

/* ABI v2 adds cross-directory rename/link; ABI v3 adds truncate protection. */
#define FS_REFER    (1ULL<<13)
#define FS_TRUNCATE (1ULL<<14)
#define FS_EXEC  (1ULL<<0)
#define FS_WRITE (1ULL<<1)
#define FS_READ  (1ULL<<2)
#define FS_RDIR  (1ULL<<3)

static long l_create(const void*a,size_t s,__u32 f){return syscall(NR_create,a,s,f);}
static long l_add(int fd,const struct pb_attr*a){return syscall(NR_add,fd,RULE_PATH_BENEATH,a,0);}
static long l_restrict(int fd){return syscall(NR_restrict,fd,0);}

static int restrict_syscalls(long abi){
    /* Pathname UNIX sockets can reach host services even across net namespaces;
       Landlock does not mediate connect(). Restrict creation in the kernel.
       Datagram socketpairs can be reconnected to a named peer, so allow only
       already-connected anonymous stream pairs for local process IPC. */
    struct sock_filter code[256];
    size_t length = 0;
#define STMT(op, value) code[length++] = (struct sock_filter)BPF_STMT(op, value)
#define JUMP(op, value, yes, no) code[length++] = (struct sock_filter)BPF_JUMP(op, value, yes, no)
#define DENY(number, error) do { JUMP(BPF_JMP|BPF_JEQ|BPF_K, number, 0, 1); STMT(BPF_RET|BPF_K, SECCOMP_RET_ERRNO|error); } while (0)
    struct sock_filter prefix[] = {
        BPF_STMT(BPF_LD|BPF_W|BPF_ABS, offsetof(struct seccomp_data, arch)),
        BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K, AGENT_AUDIT_ARCH, 1, 0),
        BPF_STMT(BPF_RET|BPF_K, SECCOMP_RET_KILL_PROCESS),
        BPF_STMT(BPF_LD|BPF_W|BPF_ABS, offsetof(struct seccomp_data, nr)),
        /* x32 syscall numbers must not bypass the native syscall checks. */
        BPF_JUMP(BPF_JMP|BPF_JSET|BPF_K, 0x40000000U, 0, 1),
        BPF_STMT(BPF_RET|BPF_K, SECCOMP_RET_KILL_PROCESS),
    };
    memcpy(code, prefix, sizeof(prefix));
    length = sizeof(prefix)/sizeof(prefix[0]);
    DENY(__NR_io_uring_setup, ENOSYS);
    DENY(__NR_clone3, ENOSYS); /* libc falls back to namespace-checked clone. */
    DENY(__NR_openat2, ENOSYS); /* opaque struct flags cannot be checked by BPF. */
    DENY(__NR_mount, EPERM);
    DENY(__NR_umount2, EPERM);
    DENY(__NR_pivot_root, EPERM);
    DENY(__NR_chroot, EPERM);
    DENY(__NR_setns, EPERM);
    DENY(__NR_unshare, EPERM);
    DENY(__NR_ptrace, EPERM);
    DENY(__NR_process_vm_readv, EPERM);
    DENY(__NR_process_vm_writev, EPERM);
    DENY(__NR_open_by_handle_at, EPERM);
    DENY(__NR_name_to_handle_at, EPERM);
    /* These syscall numbers are shared by x86_64/aarch64, including old headers. */
    const int modern[] = {424, 426, 427, 428, 429, 430, 431, 432, 433, 434, 438, 440, 442, 457, 458};
    for (size_t j=0; j < sizeof(modern)/sizeof(modern[0]); j++) DENY(modern[j], EPERM);
#ifdef __NR_kcmp
    DENY(__NR_kcmp, EPERM);
#endif
#ifdef __NR_bpf
    DENY(__NR_bpf, EPERM);
#endif
#ifdef __NR_perf_event_open
    DENY(__NR_perf_event_open, EPERM);
#endif
#ifdef __NR_keyctl
    DENY(__NR_keyctl, EPERM);
#endif
    JUMP(BPF_JMP|BPF_JEQ|BPF_K, __NR_clone, 0, 4);
    STMT(BPF_LD|BPF_W|BPF_ABS, offsetof(struct seccomp_data, args[0]));
    JUMP(BPF_JMP|BPF_JSET|BPF_K,
         CLONE_NEWNS|CLONE_NEWCGROUP|CLONE_NEWUTS|CLONE_NEWIPC|CLONE_NEWUSER|CLONE_NEWPID|CLONE_NEWNET|0x80,
         0, 1);
    STMT(BPF_RET|BPF_K, SECCOMP_RET_ERRNO|EPERM);
    STMT(BPF_RET|BPF_K, SECCOMP_RET_ALLOW);
    /* Terminal injection must never reach a supervisor's controlling tty.
       Keep ordinary terminal and GPU ioctls available. */
    JUMP(BPF_JMP|BPF_JEQ|BPF_K, __NR_ioctl, 0, 6);
    STMT(BPF_LD|BPF_W|BPF_ABS, offsetof(struct seccomp_data, args[1]));
    DENY(0x5412, EPERM); /* TIOCSTI */
    DENY(0x541c, EPERM); /* TIOCLINUX */
    STMT(BPF_RET|BPF_K, SECCOMP_RET_ALLOW);
    if (abi < 3){
        /* ABI 1/2 do not mediate truncate. ftruncate remains safe because all
           inherited file descriptors are rejected/closed and Landlock checks
           writable opens. */
#ifdef __NR_truncate
        DENY(__NR_truncate, EPERM);
#endif
#ifdef __NR_truncate64
        DENY(__NR_truncate64, EPERM);
#endif
    }
    /* Linux access mode 3 opens a file for ioctl without FMODE_READ/WRITE,
       so Landlock does not check either right. It can also be combined with
       O_TRUNC on old ABIs. Reject it on every ABI; only conventional writable
       opens may truncate on ABI 1/2. O_PATH ignores O_TRUNC and is harmless. */
#define CHECK_OPEN(number, index) do { \
        size_t start = length; \
        JUMP(BPF_JMP|BPF_JEQ|BPF_K, number, 0, 0); \
        STMT(BPF_LD|BPF_W|BPF_ABS, offsetof(struct seccomp_data, args[index])); \
        STMT(BPF_ALU|BPF_AND|BPF_K, O_ACCMODE); \
        JUMP(BPF_JMP|BPF_JEQ|BPF_K, O_ACCMODE, 0, 1); \
        STMT(BPF_RET|BPF_K, SECCOMP_RET_ERRNO|EPERM); \
        if (abi < 3){ \
            STMT(BPF_LD|BPF_W|BPF_ABS, offsetof(struct seccomp_data, args[index])); \
            STMT(BPF_ALU|BPF_AND|BPF_K, O_ACCMODE|O_TRUNC); \
            JUMP(BPF_JMP|BPF_JEQ|BPF_K, O_RDONLY|O_TRUNC, 0, 1); \
            STMT(BPF_RET|BPF_K, SECCOMP_RET_ERRNO|EPERM); \
        } \
        STMT(BPF_RET|BPF_K, SECCOMP_RET_ALLOW); \
        code[start].jf = length - start - 1; \
    } while (0)
#ifdef __NR_open
    CHECK_OPEN(__NR_open, 1);
#endif
    CHECK_OPEN(__NR_openat, 2);
#undef CHECK_OPEN
    struct sock_filter sockets[] = {
        BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K, __NR_socket, 0, 5),
        BPF_STMT(BPF_LD|BPF_W|BPF_ABS, offsetof(struct seccomp_data, args[0])),
        BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K, AF_INET, 2, 0),
        BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K, AF_INET6, 1, 0),
        BPF_STMT(BPF_RET|BPF_K, SECCOMP_RET_ERRNO|EPERM),
        BPF_STMT(BPF_RET|BPF_K, SECCOMP_RET_ALLOW),
        BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K, __NR_socketpair, 0, 7),
        BPF_STMT(BPF_LD|BPF_W|BPF_ABS, offsetof(struct seccomp_data, args[0])),
        BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K, AF_UNIX, 0, 4),
        BPF_STMT(BPF_LD|BPF_W|BPF_ABS, offsetof(struct seccomp_data, args[1])),
        BPF_STMT(BPF_ALU|BPF_AND|BPF_K, 0xf),
        BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K, SOCK_STREAM, 0, 1),
        BPF_STMT(BPF_RET|BPF_K, SECCOMP_RET_ALLOW),
        BPF_STMT(BPF_RET|BPF_K, SECCOMP_RET_ERRNO|EPERM),
        BPF_STMT(BPF_RET|BPF_K, SECCOMP_RET_ALLOW),
    };
    memcpy(code + length, sockets, sizeof(sockets));
    length += sizeof(sockets)/sizeof(sockets[0]);
    struct sock_fprog program = { .len = length, .filter = code };
    if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program)){
        perror("llrun: seccomp isolation");
        return -1;
    }
    return 0;
}

static int check_standard_descriptors(void){
    /* Landlock cannot revoke inherited fds. Only anonymous pipes and the real
       null device may cross the launcher boundary: files could disclose or
       modify private inputs, sockets could transfer private fds with SCM_RIGHTS,
       and a tty could control a host session. The trusted supervisor proxies
       public stdin/stdout/stderr through pipes. */
    for (int fd=0; fd < 3; fd++){
        struct stat st;
        struct statfs fs;
        if (fstat(fd, &st) == 0){
            if (S_ISCHR(st.st_mode) && major(st.st_rdev) == 1 && minor(st.st_rdev) == 3) continue;
            if (S_ISFIFO(st.st_mode) && fstatfs(fd, &fs) == 0 && fs.f_type == PIPEFS_MAGIC){
                /* Named FIFOs have the same inode type and filesystem magic;
                   inspect the descriptor link so only kernel pipe objects pass. */
                char proc_path[64], target[128];
                int written = snprintf(proc_path, sizeof(proc_path), "/proc/self/fd/%d", fd);
                ssize_t count = written > 0 && (size_t)written < sizeof(proc_path)
                    ? readlink(proc_path, target, sizeof(target)-1) : -1;
                if (count > 6){
                    target[count] = '\0';
                    if (!strncmp(target, "pipe:[", 6) && target[count-1] == ']') continue;
                }
            }
        }
        fprintf(stderr, "llrun: standard descriptor %d must be an anonymous pipe or /dev/null\n", fd);
        return -1;
    }
    return 0;
}

static int close_inherited(int ruleset){
    /* Do not trust RLIMIT_NOFILE: inherited descriptors may exceed its value. */
    int first = ruleset <= 3 || syscall(__NR_close_range, 3, ruleset-1, 0) == 0;
    int second = syscall(__NR_close_range, ruleset+1, UINT_MAX, 0) == 0;
    if (first && second) return 0;
    DIR *directory = opendir("/proc/self/fd");
    if (!directory){ perror("llrun: inherited descriptor inventory"); return -1; }
    int own = dirfd(directory);
    struct dirent *entry;
    for (;;){
        errno = 0;
        entry = readdir(directory);
        if (!entry){
            if (errno){ closedir(directory); return -1; }
            break;
        }
        char *end;
        long fd = strtol(entry->d_name, &end, 10);
        if (*end == '\0' && fd > 2 && fd != own && fd != ruleset && close((int)fd) && errno != EBADF){
            closedir(directory); return -1;
        }
    }
    return closedir(directory);
}

static int allow(int rs, const char* path, __u64 acc){
    int fd = open(path, O_PATH|O_CLOEXEC);
    if (fd < 0) {
        if (errno == ENOENT) return 0;
        fprintf(stderr, "llrun: open %s: %s\n", path, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st)) { close(fd); return -1; }
    if (!S_ISDIR(st.st_mode)) acc &= FS_EXEC|FS_WRITE|FS_READ|FS_TRUNCATE;
    struct pb_attr a = { .allowed_access = acc, .parent_fd = fd };
    long r = l_add(rs, &a);
    close(fd);
    if (r) fprintf(stderr, "llrun: add_rule %s: %s\n", path, strerror(errno));
    return r ? -1 : 0;
}

int main(int argc, char** argv){
    if (check_standard_descriptors()) return 98;
    long abi = l_create(NULL, 0, CREATE_RULESET_VERSION);
    if (abi < 1){
        fprintf(stderr,"llrun: Landlock ABI >= 1 required (available: %ld)\n", abi);
        return 90;
    }
    __u64 rights = 0x1fffULL | (abi >= 2 ? FS_REFER : 0) | (abi >= 3 ? FS_TRUNCATE : 0);
    struct ruleset_attr ra = { .handled_access_fs = rights };
    int rs = l_create(&ra, sizeof(ra), 0);
    if (rs < 0){ fprintf(stderr,"llrun: create_ruleset: %s\n", strerror(errno)); return 90; }
    if (rs < 3){
        int moved = fcntl(rs, F_DUPFD_CLOEXEC, 3);
        close(rs);
        if (moved < 0){ perror("llrun: ruleset descriptor"); return 90; }
        rs = moved;
    }
    if (fcntl(rs, F_SETFD, FD_CLOEXEC)){ perror("llrun: ruleset CLOEXEC"); close(rs); return 90; }

    const __u64 RO = FS_READ|FS_RDIR|FS_EXEC;
    const char* ro[] = {"/usr","/lib","/lib64","/bin","/sbin","/etc","/opt",
                        "/sys","/run", "/proc/cpuinfo", "/proc/meminfo", "/proc/stat",
                        "/proc/uptime", "/proc/loadavg", "/proc/version", "/proc/driver/nvidia/version",
                        "/proc/sys/kernel/random", "/proc/sys/vm", "/proc/self/maps", NULL};
    /* /proc/self/maps: Bun-based CLIs (claude-code 2.1.312+, grok) abort without
       reading their own memory map. The rule binds to this launcher's pid inode;
       mountinfo, cmdline and environ stay denied. */
    for (int i=0; ro[i]; i++) if (allow(rs, ro[i], RO)) return 97;
    /* CUDA writes only its driver subtree. Never grant the whole proc tree:
       mountinfo, cmdline and environ disclose host task and operator paths. */
    const char* rw[] = {"/dev/null","/dev/zero","/dev/full","/dev/random","/dev/urandom",
                        "/dev/tty","/dev/ptmx","/dev/pts","/dev/dri","/dev/infiniband",
                        "/dev/kfd","/tmp","/dev/shm","/var/tmp","/proc/driver/nvidia", NULL};
    for (int i=0; rw[i]; i++) if (allow(rs, rw[i], rights)) return 97;
    glob_t gpu = {0};
    int matched = glob("/dev/nvidia*", 0, NULL, &gpu);
    if (matched != 0 && matched != GLOB_NOMATCH) return 97;
    for (size_t j=0; j < gpu.gl_pathc; j++) if (allow(rs, gpu.gl_pathv[j], rights)) return 97;
    globfree(&gpu);

    /* parse --ro/--rw ... -- cmd */
    int i = 1;
    for (; i < argc; i++){
        if (!strcmp(argv[i],"--")) { i++; break; }
        else if (!strcmp(argv[i],"--ro") && i+1<argc) { if (allow(rs, argv[++i], RO)) return 97; }
        else if (!strcmp(argv[i],"--rw") && i+1<argc) { if (allow(rs, argv[++i], rights)) return 97; }
        else { fprintf(stderr,"llrun: bad arg %s\n", argv[i]); return 91; }
    }
    if (i >= argc){ fprintf(stderr,"llrun: no command\n"); return 92; }

    if (close_inherited(rs)) return 98;
    if (prctl(PR_SET_NO_NEW_PRIVS,1,0,0,0)){ perror("prctl"); return 93; }
    if (l_restrict(rs)){ fprintf(stderr,"llrun: restrict_self: %s\n", strerror(errno)); return 94; }
    close(rs);
    if (restrict_syscalls(abi)) return 98;

    execvp(argv[i], &argv[i]);
    fprintf(stderr,"llrun: exec %s: %s\n", argv[i], strerror(errno));
    return 95;
}
