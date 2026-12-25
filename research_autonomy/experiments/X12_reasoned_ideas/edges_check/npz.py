"""Read .npz arrays with the standard library only (no numpy on this Mac)."""
import array
import ast
import struct
import zipfile

CODES = {'f8': 'd', 'f4': 'f', 'i8': 'q', 'i4': 'i', 'i2': 'h', 'u2': 'H', 'u1': 'B', 'i1': 'b', 'b1': 'B', 'u4': 'I', 'u8': 'Q'}


def load(path, names=None):
    out = {}
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            key = info.filename[:-4]
            if names is not None and key not in names:
                out[key] = None
                continue
            raw = z.read(info)
            major = raw[6]
            n = struct.unpack('<H', raw[8:10])[0] if major == 1 else struct.unpack('<I', raw[8:12])[0]
            start = (10 if major == 1 else 12) + n
            head = ast.literal_eval(raw[(10 if major == 1 else 12):start].decode('latin1'))
            code = head['descr'][1:]
            if code == 'f2':
                cnt = (len(raw) - start) // 2
                vals = struct.unpack('<%de' % cnt, raw[start:])
                a = array.array('f', vals)
            elif code in CODES:
                a = array.array(CODES[code])
                a.frombytes(raw[start:])
            else:
                a = raw[start:start + 80]
            out[key] = (head['shape'], code, a)
    return out
