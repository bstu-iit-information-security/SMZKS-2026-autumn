#!/usr/bin/python3
# Лабораторная работа №3, вариант 12
# Целевой tracepoint: syscalls:sys_enter_connect
# Аномалия: попытка подключения к "бэкдор"-порту 31337
from bcc import BPF
import socket
import datetime

LOG_FILE = "security_audit.log"

# ==============================================================================
# 1. Kernel Space - код на C
# ==============================================================================
bpf_text = r"""
#include <uapi/linux/ptrace.h>
#include <linux/sched.h>
#include <linux/in.h>
#include <linux/in6.h>

#define BACKDOOR_PORT 31337
#define FAM_INET  2
#define FAM_INET6 10

struct alert_t {
    u32 pid;
    u32 uid;
    u16 family;
    u16 port;
    u8  daddr[16];
    char comm[TASK_COMM_LEN];
};

BPF_PERF_OUTPUT(alerts);

TRACEPOINT_PROBE(syscalls, sys_enter_connect) {
    struct alert_t a = {};
    u16 family = 0;
    u16 port = 0;
    void *uaddr = (void *)args->uservaddr;

    // Однократное копирование аргумента-указателя из user space
    bpf_probe_read_user(&family, sizeof(family), uaddr);

    if (family == FAM_INET) {
        struct sockaddr_in sin = {};
        bpf_probe_read_user(&sin, sizeof(sin), uaddr);
        port = bpf_ntohs(sin.sin_port);
        if (port != BACKDOOR_PORT)          // [ФИЛЬТР] легитимные вызовы отсекаются в ядре
            return 0;
        __builtin_memcpy(a.daddr, &sin.sin_addr.s_addr, 4);
    } else if (family == FAM_INET6) {
        struct sockaddr_in6 sin6 = {};
        bpf_probe_read_user(&sin6, sizeof(sin6), uaddr);
        port = bpf_ntohs(sin6.sin6_port);
        if (port != BACKDOOR_PORT)          // [ФИЛЬТР] то же для IPv6
            return 0;
        __builtin_memcpy(a.daddr, &sin6.sin6_addr, 16);
    } else {
        return 0;                           // [ФИЛЬТР] AF_UNIX и прочие семейства игнорируются
    }

    // Сюда доходят только вызовы connect() на порт 31337
    a.pid = bpf_get_current_pid_tgid() >> 32;
    a.uid = bpf_get_current_uid_gid() & 0xFFFFFFFF;
    a.family = family;
    a.port = port;
    bpf_get_current_comm(&a.comm, sizeof(a.comm));

    alerts.perf_submit(args, &a, sizeof(a));
    return 0;
}
"""

# ==============================================================================
# 2. Инициализация eBPF (tracepoint присоединяется автоматически)
# ==============================================================================
b = BPF(text=bpf_text)
log = open(LOG_FILE, "a", buffering=1)

print("[*] Мониторинг запущен: connect() на порт 31337. (Ctrl+C для выхода)")


# ==============================================================================
# 3. User Space - обработка событий
# ==============================================================================
def print_event(cpu, data, size):
    ev = b["alerts"].event(data)
    comm = ev.comm.decode("utf-8", "replace")
    if ev.family == 2:
        ip = socket.inet_ntop(socket.AF_INET, bytes(ev.daddr[:4]))
    else:
        ip = socket.inet_ntop(socket.AF_INET6, bytes(ev.daddr))

    print(f"[!] АЛЕРТ: PID={ev.pid} UID={ev.uid} COMM={comm} -> {ip}:{ev.port}")

    # Задание 3: запись в журнал аудита
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log.write(f"[{ts}] ALERT pid={ev.pid} uid={ev.uid} comm={comm} "
              f"syscall=connect details=backdoor port {ev.port}, dest={ip}:{ev.port}\n")


b["alerts"].open_perf_buffer(print_event)

while True:
    try:
        b.perf_buffer_poll()
    except KeyboardInterrupt:
        print("\n[*] Завершение работы монитора.")
        log.close()
        exit()
