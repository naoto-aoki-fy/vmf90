#!/usr/bin/env python3
"""Write a two-peak HMF initial distribution using NumPy and h5py."""

import argparse

import h5py
import numpy as np


def distribution(nx, nv, vmax):
    theta = -np.pi + np.arange(nx)[None, :] * (2 * np.pi / nx)
    p = -vmax + np.arange(nv)[:, None] * (2 * vmax / (nv - 1))

    def peak(theta0, p0, theta_width, p_width, tilt):
        angle = (theta - theta0 + np.pi) % (2 * np.pi) - np.pi
        momentum = p - p0 - tilt * np.sin(angle)
        return np.exp(-0.5 * ((angle / theta_width)**2 + (momentum / p_width)**2))

    return peak(-1.0, 0.65, 0.35, 0.22, 0.3) + 0.6 * peak(1.3, -0.85, 0.55, 0.31, -0.4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", default="initial.h5")
    parser.add_argument("--nx", type=int, default=256)
    parser.add_argument("--nv", type=int, default=512)
    parser.add_argument("--vmax", type=float, default=2.5)
    args = parser.parse_args()
    if args.nx < 2 or args.nv < 2 or not np.isfinite(args.vmax) or args.vmax <= 0:
        parser.error("nx and nv must be at least 2, and vmax must be finite and positive")

    f = distribution(args.nx, args.nv, args.vmax)
    with h5py.File(args.output, "x") as h5:
        h5["f"] = f


if __name__ == "__main__":
    main()
