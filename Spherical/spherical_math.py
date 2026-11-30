"""Wigner matrices, quadrature, and complex arithmetic for S2CNN."""

from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=32)
def rotation_basis(degree):
    orders = np.arange(-degree, degree + 1)
    adjacent = np.sqrt((degree - orders[:-1]) * (degree + orders[:-1] + 1)) / 2
    generator = np.diag(adjacent, 1) - np.diag(adjacent, -1)
    eigenvalues, eigenvectors = np.linalg.eigh(-1j * generator)
    return orders, eigenvalues, eigenvectors


@lru_cache(maxsize=512)
def wigner_d(degree, beta):
    _, eigenvalues, eigenvectors = rotation_basis(degree)
    phases = np.exp(1j * beta * eigenvalues)
    return ((eigenvectors * phases) @ eigenvectors.conj().T).real


def wigner_D(degree, alpha, beta, gamma):
    orders, _, _ = rotation_basis(degree)
    left = np.exp(1j * alpha * orders)
    right = np.exp(1j * gamma * orders)
    return left[:, None] * wigner_d(degree, beta) * right[None, :]


def quadrature_weights(bandwidth):
    beta = np.pi * (np.arange(2 * bandwidth) + 0.5) / (2 * bandwidth)
    odd = 2 * np.arange(bandwidth) + 1
    weight = np.sin(beta) * (np.sin(beta[:, None] * odd) / odd).sum(axis=1)
    return weight / (bandwidth * (2 * bandwidth) ** 2)


def as_complex(x):
    """
    In pytorch, a complex array is represented as a real array with an extra length-2 axis at the end.
    This function takes a real-valued array x and adds complex axis where the real part is set to x and the imaginary part is set to 0.
    """
    imaginary = torch.zeros_like(x)
    z = torch.stack((x, imaginary), dim=x.ndimension())
    return z


def complex_mm(x, y, conj_x=False, conj_y=False):
    """
    :param x: [i, k, complex] (M, K, 2)
    :param y: [k, j, complex] (K, N, 2)
    :return:  [i, j, complex] (M, N, 2)
    """
    xr = x[:, :, 0]
    xi = x[:, :, 1]
    yr = y[:, :, 0]
    yi = y[:, :, 1]
    if not conj_x and (not conj_y):
        zr = torch.mm(xr, yr) - torch.mm(xi, yi)
        zi = torch.mm(xr, yi) + torch.mm(xi, yr)
    if conj_x and (not conj_y):
        zr = torch.mm(xr, yr) + torch.mm(xi, yi)
        zi = torch.mm(xr, yi) - torch.mm(xi, yr)
    if not conj_x and conj_y:
        zr = torch.mm(xr, yr) + torch.mm(xi, yi)
        zi = torch.mm(xi, yr) - torch.mm(xr, yi)
    if conj_x and conj_y:
        zr = torch.mm(xr, yr) - torch.mm(xi, yi)
        zi = -torch.mm(xr, yi) - torch.mm(xi, yr)
    return torch.stack((zr, zi), 2)
