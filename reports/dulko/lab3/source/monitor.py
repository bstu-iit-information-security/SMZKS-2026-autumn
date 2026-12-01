#!/usr/bin/python3
import argparse
import os
from datetime import datetime
from pathlib import Path
from bcc import BPF


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("exec", "mount"))
    mode = parser.parse_args().mode
    if os.geteuid() != 0:
        parser.error("Запустите монитор с правами root.")
    base = Path(__file__).resolve().parent
    monitor = BPF(src_file=str(base / f"{mode}.c"))
    log_path = base / "security_audit.log"

    def on_event(cpu, data, size):
        event = monitor["events"].event(data)
        details = f"PID={event.pid} UID={event.uid}"
        if mode == "exec":
            name = event.comm.decode("utf-8", "replace")
            print(f"{details} execve={name!r}", flush=True)
            return
        name = event.name.decode("utf-8", "replace")
        timestamp = datetime.now().astimezone().isoformat(
            timespec="seconds")
        message = (
            f"{timestamp} {details} mount без MS_RDONLY: "
            f"{name!r} flags={event.flags:#x}"
        )
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(message + "\n")

    monitor["events"].open_perf_buffer(on_event)
    print(f"Мониторинг {mode}. Ctrl+C для остановки.", flush=True)
    try:
        while True:
            monitor.perf_buffer_poll()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
