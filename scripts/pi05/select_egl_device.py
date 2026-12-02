"""Select the sole allocated NVIDIA EGL device, excluding Mesa DRM devices."""
import ctypes
import os
import subprocess
os.environ["PYOPENGL_PLATFORM"] = "egl"
from OpenGL import EGL
from OpenGL.EGL.EXT.device_enumeration import eglQueryDevicesEXT
visible = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip().splitlines()
if len(visible) != 1:
    raise RuntimeError(f"This baseline requires exactly one allocated GPU, found {len(visible)}")
devices = (EGL.EGLDeviceEXT * 32)()
n = ctypes.c_int()
eglQueryDevicesEXT(32, devices, n)
query = ctypes.CFUNCTYPE(ctypes.c_char_p, EGL.EGLDeviceEXT, ctypes.c_int)(EGL.eglGetProcAddress(b"eglQueryDeviceStringEXT"))
candidates = [i for i in range(n.value) if b"EGL_NV_device_cuda" in (query(devices[i], 0x3055) or b"")]
if len(candidates) != 1:
    raise RuntimeError(f"Expected exactly one visible NVIDIA EGL device, got {candidates}")
print(candidates[0])
