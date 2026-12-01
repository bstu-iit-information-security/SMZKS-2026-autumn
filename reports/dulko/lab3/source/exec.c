#include <uapi/linux/ptrace.h>

struct event_t {
    u32 pid;
    u32 uid;
    char comm[128];
};

BPF_PERF_OUTPUT(events);

TRACEPOINT_PROBE(syscalls, sys_enter_execve)
{
    struct event_t event = {};
    event.pid = bpf_get_current_pid_tgid() >> 32;
    event.uid = (u32)bpf_get_current_uid_gid();
    bpf_probe_read_user_str(event.comm, sizeof(event.comm),
                            args->filename);
    events.perf_submit(args, &event, sizeof(event));
    return 0;
}
