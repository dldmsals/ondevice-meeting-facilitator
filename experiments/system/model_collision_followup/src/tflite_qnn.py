"""Minimal ctypes binding to the system TFLite C API (libtensorflowlite_c 2.16.1) + QNN TFLite delegate.
Using the system libraries keeps the TFLite runtime and libQnnTFLiteDelegate.so on matching versions."""
import ctypes as C
import os
import numpy as np

TFLITE_LIB = "/usr/lib/aarch64-linux-gnu/libtensorflowlite_c.so.2"
QNN_DELEGATE_LIB = "/usr/lib/libQnnTFLiteDelegate.so"

_t = C.CDLL(TFLITE_LIB)
_vp = C.c_void_p


class _QParams(C.Structure):
    _fields_ = [("scale", C.c_float), ("zero_point", C.c_int32)]


def _sig(name, res, *args):
    f = getattr(_t, name); f.restype = res; f.argtypes = list(args); return f


ModelCreateFromFile = _sig("TfLiteModelCreateFromFile", _vp, C.c_char_p)
OptionsCreate = _sig("TfLiteInterpreterOptionsCreate", _vp)
OptionsSetNumThreads = _sig("TfLiteInterpreterOptionsSetNumThreads", None, _vp, C.c_int32)
OptionsAddDelegate = _sig("TfLiteInterpreterOptionsAddDelegate", None, _vp, _vp)
InterpreterCreate = _sig("TfLiteInterpreterCreate", _vp, _vp, _vp)
AllocateTensors = _sig("TfLiteInterpreterAllocateTensors", C.c_int, _vp)
Invoke = _sig("TfLiteInterpreterInvoke", C.c_int, _vp)
GetInputTensor = _sig("TfLiteInterpreterGetInputTensor", _vp, _vp, C.c_int32)
GetOutputTensorCount = _sig("TfLiteInterpreterGetOutputTensorCount", C.c_int32, _vp)
GetInputTensorCount = _sig("TfLiteInterpreterGetInputTensorCount", C.c_int32, _vp)
GetOutputTensor = _sig("TfLiteInterpreterGetOutputTensor", _vp, _vp, C.c_int32)
TensorType = _sig("TfLiteTensorType", C.c_int, _vp)
TensorNumDims = _sig("TfLiteTensorNumDims", C.c_int32, _vp)
TensorDim = _sig("TfLiteTensorDim", C.c_int32, _vp, C.c_int32)
TensorByteSize = _sig("TfLiteTensorByteSize", C.c_size_t, _vp)
TensorName = _sig("TfLiteTensorName", C.c_char_p, _vp)
TensorQuant = _sig("TfLiteTensorQuantizationParams", _QParams, _vp)
CopyFrom = _sig("TfLiteTensorCopyFromBuffer", C.c_int, _vp, _vp, C.c_size_t)
CopyTo = _sig("TfLiteTensorCopyToBuffer", C.c_int, _vp, _vp, C.c_size_t)

# TfLiteType enum -> numpy
_DT = {1: np.float32, 2: np.int32, 3: np.uint8, 4: np.int64, 7: np.int16, 9: np.int8, 10: np.float16}


def _tinfo(t):
    q = TensorQuant(t)
    return {"name": TensorName(t).decode(), "shape": tuple(TensorDim(t, i) for i in range(TensorNumDims(t))),
            "dtype": _DT.get(TensorType(t), np.uint8), "scale": q.scale, "zero_point": q.zero_point}


def qnn_delegate(backend="htp", extra=None):
    d = C.CDLL(QNN_DELEGATE_LIB)
    f = d.tflite_plugin_create_delegate
    f.restype = _vp
    f.argtypes = [C.POINTER(C.c_char_p), C.POINTER(C.c_char_p), C.c_size_t, _vp]
    opts = {"backend_type": backend}
    opts.update(extra or {})
    keys = (C.c_char_p * len(opts))(*[k.encode() for k in opts])
    vals = (C.c_char_p * len(opts))(*[str(v).encode() for v in opts.values()])
    h = f(keys, vals, len(opts), None)
    if not h:
        raise RuntimeError("QNN delegate creation failed")
    return d, h


class Model:
    """backend: 'htp' (QNN HTP delegate), 'gpu' (QNN GPU delegate) or 'cpu' (TFLite CPU kernels)."""

    def __init__(self, path, backend="htp", threads=2, delegate_opts=None):
        self.backend_requested = backend
        self._keep = []
        self.model = ModelCreateFromFile(path.encode())
        if not self.model:
            raise RuntimeError(f"cannot load {path}")
        o = OptionsCreate()
        OptionsSetNumThreads(o, threads)
        if backend in ("htp", "gpu"):
            lib, h = qnn_delegate(backend, delegate_opts)
            self._keep += [lib, h]
            OptionsAddDelegate(o, h)
        self.it = InterpreterCreate(self.model, o)
        if not self.it:
            raise RuntimeError(f"interpreter create failed ({backend})")
        if AllocateTensors(self.it) != 0:
            raise RuntimeError("AllocateTensors failed")
        self.inputs = [_tinfo(GetInputTensor(self.it, i)) for i in range(GetInputTensorCount(self.it))]
        self.outputs = [_tinfo(GetOutputTensor(self.it, i)) for i in range(GetOutputTensorCount(self.it))]

    def set_input(self, i, arr):
        arr = np.ascontiguousarray(arr)
        t = GetInputTensor(self.it, i)
        if CopyFrom(t, arr.ctypes.data, arr.nbytes) != 0:
            raise RuntimeError(f"input {i} size mismatch: {arr.nbytes} vs {TensorByteSize(t)}")

    def invoke(self):
        if Invoke(self.it) != 0:
            raise RuntimeError("Invoke failed")

    def get_output(self, i, dequant=True):
        info = self.outputs[i]
        out = np.empty(info["shape"], info["dtype"])
        CopyTo(GetOutputTensor(self.it, i), out.ctypes.data, out.nbytes)
        if dequant and info["scale"] and out.dtype != np.float32:
            return (out.astype(np.float32) - info["zero_point"]) * info["scale"]
        return out


def fastrpc_open(pid=None):
    """True if the process holds an open fd to /dev/fastrpc-cdsp* (i.e. an active Hexagon DSP/HTP session)."""
    d = f"/proc/{pid or os.getpid()}/fd"
    for fd in os.listdir(d):
        try:
            if "fastrpc-cdsp" in os.readlink(os.path.join(d, fd)):
                return True
        except OSError:
            pass
    return False


def backend_label(m):
    if m.backend_requested == "cpu":
        return "CPU(TFLite)"
    if m.backend_requested == "htp":
        return "QNN-HTP(fastrpc-cdsp open)" if fastrpc_open() else "QNN-HTP?(no fastrpc fd: unverified)"
    return "QNN-GPU"
