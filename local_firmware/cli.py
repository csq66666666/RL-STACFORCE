#!/usr/bin/env python3
"""Clean serial console for SelfRising ESP32-S3 (never triggers USB-JTAG download mode)."""
import sys
import time
import threading
import serial

PORT = "/dev/ttyACM0"
BAUD = 115200


def open_clean_serial(do_reset: bool = False) -> serial.Serial:
    ser = serial.Serial()
    ser.port = PORT
    ser.baudrate = BAUD
    ser.timeout = 0.15
    ser.write_timeout = 1.0
    ser.dtr = False
    ser.rts = False
    ser.open()
    if do_reset:
        ser.dtr = False
        ser.rts = True
        time.sleep(0.05)
        ser.rts = False
        time.sleep(1.2)
    return ser


def main():
    args = sys.argv[1:]
    do_reset = False
    if "--reset" in args:
        do_reset = True
        args.remove("--reset")

    ser = open_clean_serial(do_reset=do_reset)
    # Drain any stale boot bytes
    time.sleep(0.05)
    stale = ser.read(4096)
    if do_reset and stale:
        sys.stdout.write(stale.decode("utf-8", errors="replace"))
        sys.stdout.flush()

    if args:
        for cmd in args:
            ser.write((cmd + "\n").encode("utf-8"))
            time.sleep(0.2)
        t0 = time.time()
        while time.time() - t0 < 0.6:
            data = ser.read(4096)
            if data:
                sys.stdout.write(data.decode("utf-8", errors="replace"))
                sys.stdout.flush()
        ser.close()
        return

    print(f"Connected to {PORT} @ {BAUD}. Type commands (help, status, zero, imu, getup, save). Ctrl+C to exit.")
    stop = False

    def reader():
        while not stop:
            try:
                data = ser.read(4096)
                if data:
                    sys.stdout.write(data.decode("utf-8", errors="replace"))
                    sys.stdout.flush()
            except Exception:
                break

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    try:
        for line in sys.stdin:
            ser.write((line.strip() + "\n").encode("utf-8"))
    except KeyboardInterrupt:
        pass
    finally:
        stop = True
        ser.close()


if __name__ == "__main__":
    main()
