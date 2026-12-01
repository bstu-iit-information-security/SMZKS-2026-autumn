#!/usr/bin/python3
from bcc import BPF

# 1. Kernel Space (C-код)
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

    // 1. Извлекаем PID процесса
    data.pid = bpf_get_current_pid_tgid() >> 32;
    // 2. Извлекаем UID пользователя
    data.uid = bpf_get_current_uid_gid();
    // 3. Извлекаем имя команды
    bpf_get_current_comm(&data.comm, sizeof(data.comm));
    // 4. Отправляем в user space
    events.perf_submit(ctx, &data, sizeof(data));

    return 0;
}
"""

# 2. Инициализация BCC
b = BPF(text=bpf_text)
execve_fnname = b.get_syscall_fnname("execve")
b.attach_kprobe(event=execve_fnname, fn_name="syscall__execve")

print("[*] Монитор execve запущен. Ожидание вызовов... (Ctrl+C для выхода)")

# 3. User Space (Python)
def print_event(cpu, data, size):
    event = b["events"].event(data)
    comm_name = event.comm.decode('utf-8', 'replace')
    print(f"[EXECVE] PID: {event.pid:<7} | UID: {event.uid:<5} | COMM: {comm_name}")

b["events"].open_perf_buffer(print_event)

while True:
    try:
        b.perf_buffer_poll()
    except KeyboardInterrupt:
        print("\n[*] Завершение работы.")
        exit()
