import ctypes
import os
import shutil


def resources():
    disk = shutil.disk_usage(".").free // (1024**2)
    if os.name != "nt":
        return 99999, 99999, disk
    data = (ctypes.c_ulonglong * 8)()
    data[0] = 64
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)):
        raise OSError("GlobalMemoryStatusEx")
    return data[2] >> 20, data[4] >> 20, disk


def describe():
    return (
        "available RAM %d MiB, commit headroom %d MiB, free disk %d MiB" % resources()
    )


if __name__ == "__main__":
    print(describe())
