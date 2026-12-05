"""Windows default audio device control (pure ctypes, no extra packages).

Lists the active recording devices and gets/sets the Windows default recording device for the Console and
Communications roles through the same undocumented-but-stable IPolicyConfig COM interface that Windows' own
Sound settings and tools like SoundSwitch use. ctypes is used instead of comtypes/pycaw on purpose: the in-app
updater only copies files, so a new Python dependency would never reach an already-installed copy.

Nothing here runs off Windows; importing the module is always safe.
"""
from __future__ import annotations

import ctypes
import sys
import uuid

IS_WINDOWS = sys.platform.startswith("win")

E_RENDER, E_CAPTURE = 0, 1
ROLE_CONSOLE, ROLE_MULTIMEDIA, ROLE_COMMUNICATIONS = 0, 1, 2
ROLES = {"console": ROLE_CONSOLE, "communications": ROLE_COMMUNICATIONS}
DEVICE_STATE_ACTIVE = 1

CLSID_MMDeviceEnumerator = "BCDE0395-E52F-467C-8E3D-C4579291692E"
IID_IMMDeviceEnumerator = "A95664D2-9614-4F35-A746-DE8DB63617E6"
CLSID_PolicyConfigClient = "870AF99C-171D-4F9E-AF0D-E63DF40C2BC9"
IID_IPolicyConfig = "F8679F50-850A-41CF-9C72-430F290290C8"        # SetDefaultEndpoint = vtable slot 13
IID_IPolicyConfigVista = "568B9108-44BF-40B4-9006-86AFE5B5A620"   # SetDefaultEndpoint = vtable slot 12
PKEY_FRIENDLY_NAME = ("A45C254E-DF1C-4EFD-8020-67D146A850E0", 14)
VT_LPWSTR = 31


class WinAudioError(OSError):
    pass


def _guid_bytes(s: str) -> bytes:
    return uuid.UUID(s).bytes_le


if IS_WINDOWS:  # pragma: no cover - exercised on Windows only
    from ctypes import wintypes

    class GUID(ctypes.Structure):
        _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD),
                    ("Data4", ctypes.c_ubyte * 8)]

        @classmethod
        def of(cls, s: str):
            return cls.from_buffer_copy(_guid_bytes(s))

    class PROPERTYKEY(ctypes.Structure):
        _fields_ = [("fmtid", GUID), ("pid", wintypes.DWORD)]

    class PROPVARIANT(ctypes.Structure):
        _fields_ = [("vt", wintypes.WORD), ("r1", wintypes.WORD), ("r2", wintypes.WORD), ("r3", wintypes.WORD),
                    ("ptr", ctypes.c_void_p), ("pad", ctypes.c_void_p)]

    _ole32 = ctypes.OleDLL("ole32")
    _ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, wintypes.DWORD]
    _ole32.CoInitializeEx.restype = ctypes.c_long
    _ole32.CoUninitialize.restype = None
    _ole32.CoCreateInstance.argtypes = [ctypes.POINTER(GUID), ctypes.c_void_p, wintypes.DWORD,
                                        ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
    _ole32.CoCreateInstance.restype = ctypes.c_long
    _ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    _ole32.CoTaskMemFree.restype = None
    _ole32.PropVariantClear.argtypes = [ctypes.POINTER(PROPVARIANT)]
    _ole32.PropVariantClear.restype = ctypes.c_long

    def _check(hr: int, what: str):
        if hr < 0:
            raise WinAudioError(f"{what} failed (HRESULT 0x{hr & 0xFFFFFFFF:08X})")

    def _call(obj, slot, argtypes, *args):
        """Call COM method number `slot` on interface pointer `obj`; returns the HRESULT."""
        vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.c_void_p))[0]
        fn = ctypes.cast(vtbl, ctypes.POINTER(ctypes.c_void_p))[slot]
        proto = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)
        return proto(fn)(obj, *args)

    def _release(obj):
        if obj and obj.value:
            _call(obj, 2, [])

    def _create(clsid: str, iid: str) -> ctypes.c_void_p:
        out = ctypes.c_void_p()
        _check(_ole32.CoCreateInstance(ctypes.byref(GUID.of(clsid)), None, 23, ctypes.byref(GUID.of(iid)),
                                       ctypes.byref(out)), "CoCreateInstance")
        return out

    class _Com:
        def __enter__(self):
            hr = _ole32.CoInitializeEx(None, 2)  # apartment threaded; S_OK/S_FALSE need a matching uninit
            self.inited = hr in (0, 1)
            return self

        def __exit__(self, *a):
            if self.inited:
                _ole32.CoUninitialize()

    def _device_id(dev) -> str:
        p = ctypes.c_void_p()
        _check(_call(dev, 5, [ctypes.POINTER(ctypes.c_void_p)], ctypes.byref(p)), "IMMDevice.GetId")
        try:
            return ctypes.wstring_at(p.value)
        finally:
            _ole32.CoTaskMemFree(p)

    def _device_name(dev) -> str:
        store = ctypes.c_void_p()
        _check(_call(dev, 4, [wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)], 0, ctypes.byref(store)),
               "IMMDevice.OpenPropertyStore")
        try:
            key = PROPERTYKEY(GUID.of(PKEY_FRIENDLY_NAME[0]), PKEY_FRIENDLY_NAME[1])
            pv = PROPVARIANT()
            _check(_call(store, 5, [ctypes.POINTER(PROPERTYKEY), ctypes.POINTER(PROPVARIANT)],
                         ctypes.byref(key), ctypes.byref(pv)), "IPropertyStore.GetValue")
            try:
                return ctypes.wstring_at(pv.ptr) if pv.vt == VT_LPWSTR and pv.ptr else ""
            finally:
                _ole32.PropVariantClear(ctypes.byref(pv))
        finally:
            _release(store)

    def list_endpoints(flow: int = E_CAPTURE) -> list[dict]:
        with _Com():
            enum = _create(CLSID_MMDeviceEnumerator, IID_IMMDeviceEnumerator)
            try:
                coll = ctypes.c_void_p()
                _check(_call(enum, 3, [wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)],
                             flow, DEVICE_STATE_ACTIVE, ctypes.byref(coll)), "EnumAudioEndpoints")
                try:
                    n = wintypes.UINT()
                    _check(_call(coll, 3, [ctypes.POINTER(wintypes.UINT)], ctypes.byref(n)), "GetCount")
                    out = []
                    for i in range(n.value):
                        dev = ctypes.c_void_p()
                        _check(_call(coll, 4, [wintypes.UINT, ctypes.POINTER(ctypes.c_void_p)], i, ctypes.byref(dev)), "Item")
                        try:
                            out.append({"id": _device_id(dev), "name": _device_name(dev)})
                        finally:
                            _release(dev)
                    return out
                finally:
                    _release(coll)
            finally:
                _release(enum)

    def get_default(role: int, flow: int = E_CAPTURE):
        with _Com():
            enum = _create(CLSID_MMDeviceEnumerator, IID_IMMDeviceEnumerator)
            try:
                dev = ctypes.c_void_p()
                hr = _call(enum, 4, [wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)],
                           flow, role, ctypes.byref(dev))
                if hr < 0:      # 0x80070490 = no such device (no default set)
                    return None
                try:
                    return _device_id(dev)
                finally:
                    _release(dev)
            finally:
                _release(enum)

    def set_default(device_id: str, role: int):
        with _Com():
            last = None
            for iid, slot in ((IID_IPolicyConfig, 13), (IID_IPolicyConfigVista, 12)):
                try:
                    pc = _create(CLSID_PolicyConfigClient, iid)
                except WinAudioError as e:
                    last = e
                    continue
                try:
                    _check(_call(pc, slot, [ctypes.c_wchar_p, ctypes.c_int], device_id, role), "SetDefaultEndpoint")
                    return
                finally:
                    _release(pc)
            raise last or WinAudioError("IPolicyConfig is not available on this Windows version")
else:
    def list_endpoints(flow: int = E_CAPTURE) -> list[dict]:
        raise WinAudioError("Windows only")

    def get_default(role: int, flow: int = E_CAPTURE):
        raise WinAudioError("Windows only")

    def set_default(device_id: str, role: int):
        raise WinAudioError("Windows only")
