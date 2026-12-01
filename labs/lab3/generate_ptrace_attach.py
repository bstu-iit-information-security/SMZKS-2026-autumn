#!/usr/bin/python3
import os
import sys
import time
import ctypes

PTRACE_ATTACH = 16
PTRACE_DETACH = 17

libc = ctypes.CDLL("libc.so.6")

child_pid = os.fork()

if child_pid == 0:
    # Дочерний процесс: просто ждет
    time.sleep(10)
    os._exit(0)
else:
    # Родительский процесс
    print(f"[*] Родительский PID: {os.getpid()}, создан дочерний PID: {child_pid}")
    time.sleep(1)
    
    print(f"[*] Вызов PTRACE_ATTACH к целевому PID: {child_pid}...")
    res = libc.ptrace(PTRACE_ATTACH, child_pid, 0, 0)
    if res == 0:
        print("[+] Успешно выполнен PTRACE_ATTACH!")
    else:
        print("[-] Ошибка вызова ptrace")
        
    time.sleep(1)
    libc.ptrace(PTRACE_DETACH, child_pid, 0, 0)
    print("[*] Выполнен PTRACE_DETACH, завершение теста.")
