import shiboken6 as _shiboken

SIP_VERSION = 0x60700

def isdeleted(obj):
    return not _shiboken.isValid(obj)

def wrapinstance(ptr, klass):
    return _shiboken.wrapInstance(ptr, klass)

def unwrapinstance(obj):
    return _shiboken.getCppPointer(obj)[0]

voidptr = _shiboken.VoidPtr
