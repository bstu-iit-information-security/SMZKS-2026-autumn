#!/usr/bin/python3
from bcc import BPF
import ctypes as ct
import datetime
import os

# Создаем папку logs, если ее нет
os.makedirs("logs", exist_ok=True)
LOG_FILE = "logs/security_audit.log"

# C-код зонда с фильтрацией в ядре
bpf_text = """
#include <uapi/linux/ptrace.h>
#include <linux/sched.h>

#define PTRACE_ATTACH 16

struct ptrace_event_t {
    u32 caller_pid;
    u32 caller_uid;
    s32 target_pid;
    u32 request;
    char comm[TASK_COMM_LEN];
};

BPF_PERF_OUTPUT(ptrace_events);

// Tracepoint системного вызова ptrace
TRACEPOINT_PROBE(syscalls, sys_enter_ptrace) {
    // ЗАДАНИЕ 2: Фильтрация в пространстве ядра!
    // Пропускаем дальше только попытки PTRACE_ATTACH (код 16)
    if (args->request != PTRACE_ATTACH) {
        return 0;
    }

    struct ptrace_event_t event = {};
    event.caller_pid = (u32)(bpf_get_current_pid_tgid() >> 32);
    event.caller_uid = (u32)(bpf_get_current_uid_gid() & 0xffffffffULL);
    event.target_pid = (s32)args->pid;
    event.request = (u32)args->request;
    bpf_get_current_comm(&event.comm, sizeof(event.comm));

    // Отправка в Python только аномального события
    ptrace_events.perf_submit(args, &event, sizeof(event));
    return 0;
}
"""

b = BPF(text=bpf_text)
print("[*] Монитор безопасности (Вариант 4: PTRACE_ATTACH) активен.")
print(f"[*] Запись аудита ведется в: {LOG_FILE}")
print("[*] Ожидание аномалий... (Ctrl+C для выхода)")

# ЗАДАНИЕ 3: Обработчик события и запись в файл аудита
def handle_ptrace_event(cpu, data, size):
    event = b["ptrace_events"].event(data)
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    comm_name = event.comm.decode('utf-8', 'replace')

    log_line = (
        f"[{now}] ALERT | EVENT=PTRACE_ATTACH | "
        f"CALLER_PID={event.caller_pid} | UID={event.caller_uid} | "
        f"TARGET_PID={event.target_pid} | REQUEST={event.request} | COMM={comm_name}\n"
    )

    # Вывод в консоль
    print("\n" + "!" * 60)
    print(f"[!] ОБНАРУЖЕНА АНОМАЛИЯ: Попытка PTRACE_ATTACH!")
    print(f"    Процесс: {comm_name} (PID: {event.caller_pid}, UID: {event.caller_uid})")
    print(f"    Целевой PID: {event.target_pid}")
    print("!" * 60)

    # Запись в файл security_audit.log
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(log_line)

b["ptrace_events"].open_perf_buffer(handle_ptrace_event)

while True:
    try:
        b.perf_buffer_poll()
    except KeyboardInterrupt:
        print("\n[*] Завершение работы монитора.")
        exit()
