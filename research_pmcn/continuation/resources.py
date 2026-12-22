"""Read the host's thermal state without altering power or thermal settings."""

import ctypes
from functools import lru_cache


@lru_cache(maxsize=1)
def thermal_api():
    # NSProcessInfo is an Objective-C API. Distinct objc_msgSend signatures
    # are needed for object pointers and the NSInteger thermal return.
    foundation = ctypes.CDLL('/System/Library/Frameworks/Foundation.framework/Foundation')
    objc = ctypes.CDLL('/usr/lib/libobjc.A.dylib')
    ptr = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.objc_getClass.restype = ptr
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ptr
    dispatch = ctypes.cast(objc.objc_msgSend, ptr).value
    send_object = ctypes.CFUNCTYPE(ptr,ptr,ptr)(dispatch)
    send_int = ctypes.CFUNCTYPE(ctypes.c_long,ptr,ptr)(dispatch)
    instance = send_object(objc.objc_getClass(b'NSProcessInfo'),objc.sel_registerName(b'processInfo'))
    return foundation,objc,instance,objc.sel_registerName(b'thermalState'),send_int


def thermal_state():
    _, _, process, selector, state = thermal_api()
    result = state(process,selector)
    if result not in (0,1,2,3):
        raise OSError(f'Unexpected NSProcessInfo thermal value {result}')
    return result


def guard_thermal():
    state = thermal_state()
    if state >= 2:
        raise MemoryError(f'Host thermal state is {state}. Resume when the host cools.')
    return state
