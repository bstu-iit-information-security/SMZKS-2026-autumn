#include <uapi/linux/ptrace.h>
#include <uapi/linux/mount.h>

struct event_t {
    u32 pid;
    u32 uid;
    u64 flags;
    char name[128];
};

BPF_PERF_OUTPUT(events);

TRACEPOINT_PROBE(syscalls, sys_enter_mount)
{
    if (args->flags & MS_RDONLY)
        return 0;

    struct event_t event = {};
    event.pid = bpf_get_current_pid_tgid() >> 32;
    event.uid = (u32)bpf_get_current_uid_gid();
    event.flags = args->flags;
    bpf_probe_read_user_str(event.name, sizeof(event.name),
                            args->dir_name);
    events.perf_submit(args, &event, sizeof(event));
    return 0;
}
