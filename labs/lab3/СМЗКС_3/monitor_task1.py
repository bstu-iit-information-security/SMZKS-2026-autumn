#!/usr/bin/python3
from bcc import BPF

# ==============================================================================
# 1. Kernel Space - код на C
# ==============================================================================
bpf_text = """
#include <uapi/linux/ptrace.h>
#include <linux/sched.h>

struct data_t {
    u32 pid;
    u32 uid;
    char comm[TASK_COMM_LEN];
};

BPF_PERF_OUTPUT(events);

int syscall__execve(struct pt_regs *ctx) {
    struct data_t data = {};

    data.pid = bpf_get_current_pid_tgid() >> 32;
    data.uid = bpf_get_current_uid_gid() & 0xFFFFFFFF;
    bpf_get_current_comm(&data.comm, sizeof(data.comm));

    events.perf_submit(ctx, &data, sizeof(data));
    return 0;
}
"""

# ==============================================================================
# 2. Инициализация eBPF
# ==============================================================================
b = BPF(text=bpf_text)
execve_fnname = b.get_syscall_fnname("execve")
b.attach_kprobe(event=execve_fnname, fn_name="syscall__execve")

print("[*] Мониторинг запущен. Ожидание вызовов execve... (Нажмите Ctrl+C для выхода)")


# ==============================================================================
# 3. User Space - обработка событий в Python
# ==============================================================================
def print_event(cpu, data, size):
    event = b["events"].event(data)
    print(f"Перехват! PID: {event.pid}  UID: {event.uid}  COMM: {event.comm.decode('utf-8', 'replace')}")


b["events"].open_perf_buffer(print_event)

while True:
    try:
        b.perf_buffer_poll()
    except KeyboardInterrupt:
        print("\n[*] Завершение работы монитора.")
        exit()
