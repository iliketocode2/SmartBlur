"""Windows scheduling tweaks for a real-time camera pipeline.

On hybrid Intel laptops (P-cores plus low-power E-cores), Windows applies power throttling
(EcoQoS) to processes it considers background, such as one launched from a terminal
with no focused window. That pins the work to slow E-cores and made every SmartBlur
stage 2-4x slower. Opting out restores P-core scheduling.
"""

from __future__ import annotations

import ctypes
import logging
import sys

log = logging.getLogger(__name__)

PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1
PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION = 0x4
ProcessPowerThrottling = 4
HIGH_PRIORITY_CLASS = 0x00000080


class _PowerThrottlingState(ctypes.Structure):
    _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]


def tune_process(high_priority: bool = True) -> list[str]:
    """Opt this process out of EcoQoS throttling and raise its priority. Returns what was applied."""
    if sys.platform != "win32":
        return []
    applied = []
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE   # 64-bit pseudo-handle; default c_int truncates it
    kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.SetProcessInformation.restype = wintypes.BOOL
    kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetPriorityClass.restype = wintypes.BOOL
    proc = kernel32.GetCurrentProcess()
    state = _PowerThrottlingState(
        PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        PROCESS_POWER_THROTTLING_EXECUTION_SPEED | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
        0,  # StateMask 0 with ControlMask set = explicitly turn throttling OFF
    )
    if kernel32.SetProcessInformation(proc, ProcessPowerThrottling, ctypes.byref(state), ctypes.sizeof(state)):
        applied.append("no-EcoQoS")
    else:
        log.warning("Could not disable power throttling (error %s)", ctypes.get_last_error())
    if high_priority and kernel32.SetPriorityClass(proc, HIGH_PRIORITY_CLASS):
        applied.append("high-priority")
    return applied
