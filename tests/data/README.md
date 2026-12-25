# Legacy CLI regression data

`hmf_5ab7b6b.npz` contains results captured before the migration from the
unmodified `5ab7b6b` CLI built with `h5fc -O3`. The same physical array
was loaded in all four runs using `IC=from_file` and
`IC_normalization=none`. Its discrete mass is approximately `0.4235461`.

Common settings were `Nx=12`, `Nv=15`, `vmax=2.75`, `DT=0.073`,
`n_top=4`, `n_images=4`, `Nedf=11`, `n_pmoments=3`, and
`n_hmoments=3`. Standard HMF used `Hfield=0`. HMFext used
`Hfield=0.29` and the legacy default coupling of one. Each model was run
with `n_steps=1` and `n_steps=4`.

The archive includes the input as `initial` and the coordinates as `theta`
and `p`. The input was computed from these coordinates as follows:

```python
f = (0.045 * (1.0 + 0.31 * np.cos(theta) + 0.23 * np.sin(theta)
              + 0.19 * np.cos(2 * theta))
     * np.exp(-1.4 * (p[:, None] - 0.27 - 0.24 * np.sin(theta))**2))
```

Output keys are prefixed with the model and step count, such as `HMFext_4_f`.
Each result includes frame zero and all four completed outer iterations. The
duplicate position endpoint in the CLI's `f` snapshots was dropped. All
values were copied without rounding. The archive supplies the expected values
directly to `make test`.
