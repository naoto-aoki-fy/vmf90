"""NumPy and ctypes bindings for the HMF Vlasov solver."""

import ctypes as ct
import operator
from pathlib import Path
from threading import Lock
import weakref

import numpy as np

__all__ = ["HMF", "HMFError", "Observables"]

_LIBRARY = Path(__file__).resolve().parent / "build" / "libhmf.so"
_HANDLE = ct.c_void_p
_INT = ct.c_int
_SIZE = ct.c_size_t
_DOUBLE = ct.c_double
_ARRAY = ct.POINTER(_DOUBLE)


class HMFError(RuntimeError):
    """The solver reported an unavailable operation or invalid state."""


class Observables(ct.Structure):
    """Scalar measurements from the distribution at the time of the request."""

    _fields_ = [
        ("time", _DOUBLE),
        ("mass", _DOUBLE),
        ("energy", _DOUBLE),
        ("momentum", _DOUBLE),
        ("mx", _DOUBLE),
        ("my", _DOUBLE),
        ("i2", _DOUBLE),
        ("i3", _DOUBLE),
        ("en_int", _DOUBLE),
        ("en_kin", _DOUBLE),
    ]


def _load_library(path):
    lib = ct.CDLL(str(Path(path).resolve()))
    signatures = {
        "hmf_create": (
            ct.POINTER(_HANDLE), _INT, _INT, _DOUBLE, _DOUBLE, _INT,
            _INT, _DOUBLE, _DOUBLE, _INT, _INT, _INT,
        ),
        "hmf_destroy": (ct.POINTER(_HANDLE),),
        "hmf_set_f": (_HANDLE, _ARRAY, _INT, _INT, _INT, _INT),
        "hmf_advance": (_HANDLE,),
        "hmf_get_time": (_HANDLE, ct.POINTER(_DOUBLE)),
        "hmf_get_grid": (_HANDLE, _ARRAY, _SIZE, _ARRAY, _SIZE),
        "hmf_get_f": (_HANDLE, _ARRAY, _INT, _INT),
        "hmf_get_rho": (_HANDLE, _ARRAY, _SIZE),
        "hmf_get_phi": (_HANDLE, _ARRAY, _SIZE),
        "hmf_get_magnetization": (_HANDLE, _ARRAY),
        "hmf_get_observables": (_HANDLE, ct.POINTER(Observables)),
        "hmf_get_pn": (_HANDLE, _ARRAY, _SIZE),
        "hmf_get_hn": (_HANDLE, _ARRAY, _SIZE),
        "hmf_get_edf": (_HANDLE, _ARRAY, _ARRAY, _SIZE),
    }
    for name, args in signatures.items():
        function = getattr(lib, name)
        function.argtypes = args
        function.restype = _INT
    lib.hmf_strerror.argtypes = (_INT,)
    lib.hmf_strerror.restype = ct.c_char_p
    return lib


def _check(lib, status):
    if status == 0:
        return
    error_type = {
        1: ValueError,
        2: MemoryError,
        5: ValueError,
        6: FloatingPointError,
    }.get(status, HMFError)
    raise error_type(lib.hmf_strerror(status).decode("ascii"))


def _integer(name, value):
    value = operator.index(value)
    if not 0 <= value < 2 ** (ct.sizeof(_INT) * 8 - 1):
        raise ValueError(f"{name} must be a nonnegative C int")
    return value


class HMF:
    """One HMF or HMFext simulation with a fixed grid and time step."""

    def __init__(
        self, nx, nv, vmax, dt, n_steps, *, model="HMF", epsilon=1.0, hfield=0.0,
        n_pmoments=0, n_hmoments=0, edf_bins=0, library_path=None,
    ):
        self._nx = _integer("nx", nx)
        self._nv = _integer("nv", nv)
        n_steps = _integer("n_steps", n_steps)
        self._n_pmoments = _integer("n_pmoments", n_pmoments)
        self._n_hmoments = _integer("n_hmoments", n_hmoments)
        self._edf_bins = _integer("edf_bins", edf_bins)
        try:
            model_id = {"HMF": 0, "HMFext": 1}[model]
        except (KeyError, TypeError):
            raise ValueError("model must be 'HMF' or 'HMFext'") from None

        self._lib = _load_library(_LIBRARY if library_path is None else library_path)
        self._lock = Lock()
        self._handle = _HANDLE()
        _check(self._lib, self._lib.hmf_create(
            ct.byref(self._handle), self._nx, self._nv, vmax, dt, n_steps,
            model_id, epsilon, hfield, self._n_pmoments, self._n_hmoments, self._edf_bins,
        ))
        self._destroy = weakref.finalize(self, self._lib.hmf_destroy, ct.byref(self._handle))

    def __enter__(self):
        with self._lock:
            if not self._handle:
                raise HMFError("simulation is closed")
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def close(self):
        """Release the native state. This method can be called repeatedly."""
        with self._lock:
            if self._handle:
                _check(self._lib, self._destroy())

    def _call(self, name, *args):
        with self._lock:
            if not self._handle:
                raise HMFError("simulation is closed")
            _check(self._lib, getattr(self._lib, name)(self._handle, *args))

    def set_f(self, f, *, normalization="none", allow_negative=True):
        """Copy an array of shape (nv, nx) into the solver and reset time."""
        try:
            mode = {"none": 0, "auto": 1, "check": 2}[normalization]
        except (KeyError, TypeError):
            raise ValueError("normalization must be 'none', 'auto', or 'check'") from None
        if not isinstance(allow_negative, (bool, np.bool_)):
            raise TypeError("allow_negative must be a boolean")
        values = np.asarray(f)
        if values.shape != (self._nv, self._nx):
            raise ValueError(f"f must have shape ({self._nv}, {self._nx})")
        if np.iscomplexobj(values):
            raise ValueError("f must contain real values")
        values = np.require(values, dtype=np.float64, requirements=("C", "A"))
        self._call("hmf_set_f", values.ctypes.data_as(_ARRAY), self._nx, self._nv,
                   mode, int(allow_negative))

    def advance(self):
        """Advance by the number of basic time steps specified at creation."""
        self._call("hmf_advance")

    @property
    def time(self):
        value = _DOUBLE()
        self._call("hmf_get_time", ct.byref(value))
        return value.value

    def grid(self):
        """Return the position and momentum coordinates as (theta, p)."""
        theta = np.empty(self._nx, dtype=np.float64)
        p = np.empty(self._nv, dtype=np.float64)
        self._call("hmf_get_grid", theta.ctypes.data_as(_ARRAY), theta.size,
                   p.ctypes.data_as(_ARRAY), p.size)
        return theta, p

    def get_f(self):
        """Return an independent C-contiguous copy of the distribution."""
        values = np.empty((self._nv, self._nx), dtype=np.float64)
        self._call("hmf_get_f", values.ctypes.data_as(_ARRAY), self._nx, self._nv)
        return values

    def _vector(self, name, size):
        values = np.empty(size, dtype=np.float64)
        self._call(name, values.ctypes.data_as(_ARRAY), size)
        return values

    def get_rho(self):
        """Return the position marginal."""
        return self._vector("hmf_get_rho", self._nx)

    def get_phi(self):
        """Return the momentum marginal."""
        return self._vector("hmf_get_phi", self._nv)

    def get_magnetization(self):
        """Return the magnetization as (mx, my)."""
        values = (_DOUBLE * 2)()
        self._call("hmf_get_magnetization", values)
        return tuple(values)

    def observables(self):
        """Return scalar measurements of the current distribution."""
        values = Observables()
        self._call("hmf_get_observables", ct.byref(values))
        return values

    def get_pn(self):
        """Return the momentum moments in ascending order, starting at one."""
        return self._vector("hmf_get_pn", self._n_pmoments)

    def get_hn(self):
        """Return the single-particle energy moments, starting at order one."""
        return self._vector("hmf_get_hn", self._n_hmoments)

    def get_edf(self):
        """Return (energy bin edges, density values)."""
        edges = np.empty(self._edf_bins + 1, dtype=np.float64)
        values = np.empty(self._edf_bins, dtype=np.float64)
        self._call("hmf_get_edf", edges.ctypes.data_as(_ARRAY), values.ctypes.data_as(_ARRAY),
                   values.size)
        return edges, values
