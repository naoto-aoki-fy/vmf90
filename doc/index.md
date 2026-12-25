HMF library API {#mainpage}
===========================

```mermaid
flowchart LR
    Python["Python experiment code"] --> Wrapper["HMF class<br/>ctypes and NumPy"]
    Wrapper <-->|"Opaque handle and copied arrays"| API
    subgraph Library["libhmf.so"]
        API["C API · ISO_C_BINDING"] --> HMF["Per-handle HMF state"]
        HMF --> Vlasov["Vlasov time evolution"]
        Vlasov --> Spline["Cubic spline interpolation"]
    end
```

## Grid and time evolution

Position is periodic on `[-π, π)` with `nx` samples spaced by `2π/nx`.
Momentum has `nv` samples from `-vmax` through `vmax`, spaced by
`2*vmax/(nv-1)`. Both dimensions must have at least two points. Momentum
advection uses the existing spline interpolation and sets the value to zero
when its departure point reaches or crosses either momentum boundary.

The grid, positive time step `dt`, and positive step count `n_steps` are fixed
at creation. Time starts at zero. An advance starts with a half-step in position
and ends with another half-step in position. It applies one full momentum step
per basic time step and full position steps between them. Time is incremented
by `dt` after each basic step. Diagnostics are calculated from the current
distribution when requested, independently of the advance schedule.

A distribution buffer contains `nv` rows of `nx` native 64-bit floating-point
values. Entry `f[j, i]` is the distribution at momentum index `j` and position
index `i`. A C buffer uses offset `j*nx + i`. The library copies inputs and
outputs and adds the periodic position endpoint internally.

The discrete mass is `sum(f) * dx * dv`. Distribution values and mass must be
finite, and mass must be positive. The three normalization settings are:

| Mode | Effect |
| --- | --- |
| `none` | Copy the input values as supplied. This is the default in Python. |
| `auto` | Divide each input value by the discrete mass. |
| `check` | Require mass to be within `1e-10` of one and copy the input values as supplied. |

Negative values are allowed by default in Python. A successful `set_f`
resets time to zero. If a replacement is rejected, the previous distribution
and time are retained. To resume from the end of an advance, set the saved
distribution in an instance with the same solver settings and record the
original time as an offset in the experiment code.

## Python

```python
HMF(nx, nv, vmax, dt, n_steps, *, model="HMF", epsilon=1.0, hfield=0.0,
    n_pmoments=0, n_hmoments=0, edf_bins=0, library_path=None)
```

Use `model="HMFext"` to configure a coupling `epsilon` or an external field
`hfield` along the cosine component. With `model="HMF"`, those parameters must
take the defaults `1.0` and `0.0`. The moment counts are nonnegative.
`edf_bins` accepts zero or at least two. A count of zero disables that
diagnostic. The default shared library path is `build/libhmf.so` relative to
`hmf.py`. Use `library_path` to load a library from another location.

| Operation | Result |
| --- | --- |
| `set_f(f, normalization="none", allow_negative=True)` | Copy real, array-like input of shape `(nv, nx)`, converted to C-contiguous `float64`. |
| `advance()` | Evolve the current distribution by `n_steps` basic steps. |
| `time` | Current simulation time. |
| `grid()` | Two NumPy arrays `(theta, p)` of lengths `nx` and `nv`. |
| `get_f()` | Independent C-contiguous `float64` array of shape `(nv, nx)`. |
| `get_rho()`, `get_phi()` | Position and momentum marginals of lengths `nx` and `nv`. |
| `get_magnetization()` | The tuple `(mx, my)`. |
| `observables()` | An object with `time`, `mass`, `energy`, `momentum`, `mx`, `my`, `i2`, `i3`, `en_int`, and `en_kin` attributes. |
| `get_pn()`, `get_hn()` | Momentum and single-particle Hamiltonian moments in ascending order, starting at one. |
| `get_edf()` | Two NumPy arrays `(edges, values)` of lengths `edf_bins + 1` and `edf_bins`. |
| `close()` | Release the Fortran state. Safe to call repeatedly. |

Time and grid coordinates are available before setting the distribution.
Use a `with` block to close the simulation when it exits. Returned arrays
remain usable after closing it.

Invalid C API arguments and distributions raise `ValueError`, allocation
failures raise `MemoryError`, and non-finite evolution failures raise
`FloatingPointError`. Calling a diagnostic that is disabled, requiring a
distribution before it is set, or using a closed simulation raises
`hmf.HMFError`, a subclass of `RuntimeError`.

## C

Include [hmf.h](../include/hmf.h) and link against the shared library with
`-Lbuild -lhmf`. The dynamic linker needs to be able to find `libhmf.so`
at runtime. For example, from the repository root:

```sh
cc -Iinclude example.c -Lbuild -lhmf -o example
LD_LIBRARY_PATH="$PWD/build" ./example
```

Initialize an `hmf_handle` variable to `NULL` before passing its address to
`hmf_create`. Creation leaves it `NULL` on error. Pass the handle itself to
computation functions and its address to `hmf_destroy`, which releases the
state and sets the handle to `NULL`. Destroying a variable that already
contains a `NULL` handle succeeds. Use only live handles returned by
`hmf_create` and serialize access to each handle, including destruction. Separate
handles own independent state.

Use the `hmf_model` and `hmf_normalization` constants from the header. Set
`allow_negative` to 1 to allow negative values or 0 to reject them. Pass the
exact grid dimensions and configured output lengths to the corresponding
functions. Callers own their buffers and must provide valid, aligned,
non-overlapping storage with capacity for the documented number of elements.
`hmf_get_magnetization` writes two doubles in `mx, my` order.
`hmf_get_observables` fills an `hmf_observables` struct. The time and grid
getters may be called immediately after creation.

All functions except `hmf_strerror` return an `hmf_status` value. The status
is `HMF_OK` on success. `hmf_strerror` returns a static, NUL-terminated
description of a status code. Use output buffers only after a successful return.

## Diagnostic conventions

The marginals use the original grid sums multiplied by the spacing of the
integrated coordinate. Magnetization, momentum, kinetic energy, and the
moments use the distribution's actual normalization. Interaction energy
retains the original HMF or HMFext formula. Total energy is `en_int + en_kin`,
and `i2` and `i3` are the grid integrals of the second and third powers of
the distribution.

The EDF covers the legacy range from `-1` through `vmax**2 / 2 + 1`.
Values outside that range accumulate in the first or last bin. Each value is
a density per unit energy. The EDF and Hamiltonian moments use the original
single-particle energy expression, including its external-field term.
