"""S2CNN operators that lift spherical inputs from S² to SO(3)."""

import logging
import math
from functools import lru_cache

import numpy as np
import torch
from torch.nn import Module, Parameter

from so3_ops import SO3_ifft_real
from spherical_math import as_complex, complex_mm, quadrature_weights, wigner_d, wigner_D


class S2Convolution(Module):

    def __init__(self, nfeature_in, nfeature_out, b_in, b_out, grid):
        """
        :param nfeature_in: number of input fearures
        :param nfeature_out: number of output features
        :param b_in: input bandwidth (precision of the input SOFT grid)
        :param b_out: output bandwidth
        :param grid: points of the sphere defining the kernel, tuple of (alpha, beta)'s
        """
        super(S2Convolution, self).__init__()
        self.nfeature_in = nfeature_in
        self.nfeature_out = nfeature_out
        self.b_in = b_in
        self.b_out = b_out
        self.grid = grid
        self.kernel = Parameter(torch.empty(nfeature_in, nfeature_out, len(grid)).uniform_(-1, 1))
        self.scaling = 1.0 / math.sqrt(len(self.grid) * self.nfeature_in * self.b_out ** 4.0 / self.b_in ** 2.0)
        self.bias = Parameter(torch.zeros(1, nfeature_out, 1, 1, 1))

    def forward(self, x):
        """
        :x:      [batch, feature_in,  beta, alpha]
        :return: [batch, feature_out, beta, alpha, gamma]
        """
        assert x.size(1) == self.nfeature_in
        assert x.size(2) == 2 * self.b_in
        assert x.size(3) == 2 * self.b_in
        x = S2_fft_real.apply(x, self.b_out)
        y = s2_rft(self.kernel * self.scaling, self.b_out, self.grid)
        z = s2_mm(x, y)
        z = SO3_ifft_real.apply(z)
        z = z + self.bias
        return z


def s2_near_identity_grid(max_beta=np.pi / 8, n_alpha=8, n_beta=3):
    """
    :return: rings around the north pole
    size of the kernel = n_alpha * n_beta
    """
    beta = np.arange(start=1, stop=n_beta + 1, dtype=np.float64) * max_beta / n_beta
    alpha = np.linspace(start=0, stop=2 * np.pi, num=n_alpha, endpoint=False)
    B, A = np.meshgrid(beta, alpha, indexing='ij')
    B = B.flatten()
    A = A.flatten()
    grid = np.stack((B, A), axis=1)
    return tuple((tuple(ba) for ba in grid))


def s2_equatorial_grid(max_beta=0, n_alpha=32, n_beta=1):
    """
    :return: rings around the equator
    size of the kernel = n_alpha * n_beta
    """
    beta = np.linspace(start=np.pi / 2 - max_beta, stop=np.pi / 2 + max_beta, num=n_beta, endpoint=True)
    alpha = np.linspace(start=0, stop=2 * np.pi, num=n_alpha, endpoint=False)
    B, A = np.meshgrid(beta, alpha, indexing='ij')
    B = B.flatten()
    A = A.flatten()
    grid = np.stack((B, A), axis=1)
    return tuple((tuple(ba) for ba in grid))


def s2_soft_grid(b):
    beta = (np.arange(2 * b) + 0.5) / (2 * b) * np.pi
    alpha = np.linspace(start=0, stop=2 * np.pi, num=2 * b, endpoint=False)
    B, A = np.meshgrid(beta, alpha, indexing='ij')
    B = B.flatten()
    A = A.flatten()
    grid = np.stack((B, A), axis=1)
    return tuple((tuple(ba) for ba in grid))


def s2_fft(x, for_grad=False, b_out=None):
    """
    :param x: [..., beta, alpha, complex]
    :return:  [l * m, ..., complex]
    """
    assert x.size(-1) == 2
    b_in = x.size(-2) // 2
    assert x.size(-2) == 2 * b_in
    assert x.size(-3) == 2 * b_in
    if b_out is None:
        b_out = b_in
    assert b_out <= b_in
    batch_size = x.size()[:-3]
    x = x.view(-1, 2 * b_in, 2 * b_in, 2)
    '\n    :param x: [batch, beta, alpha, complex] (nbatch, 2 * b_in, 2 * b_in, 2)\n    :return: [l * m, batch, complex] (b_out**2, nbatch, 2)\n    '
    nspec = b_out ** 2
    nbatch = x.size(0)
    wigner = _setup_s2_wigner(b_in, nl=b_out, weighted=not for_grad, device=x.device)
    wigner = wigner.view(2 * b_in, -1)
    x = torch.view_as_real(torch.fft.fft(torch.view_as_complex(x)))
    output = x.new_empty((nspec, nbatch, 2))
    for l in range(b_out):
        s = slice(l ** 2, l ** 2 + 2 * l + 1)
        xx = torch.cat((x[:, :, -l:], x[:, :, :l + 1]), dim=2) if l > 0 else x[:, :, :1]
        output[s] = torch.einsum('bm,zbmc->mzc', (wigner[:, s], xx))
    output = output.view(-1, *batch_size, 2)
    return output


def s2_ifft(x, for_grad=False, b_out=None):
    """
    :param x: [l * m, ..., complex]
    """
    assert x.size(-1) == 2
    nspec = x.size(0)
    b_in = round(nspec ** 0.5)
    assert nspec == b_in ** 2
    if b_out is None:
        b_out = b_in
    assert b_out >= b_in
    batch_size = x.size()[1:-1]
    x = x.view(nspec, -1, 2)
    '\n    :param x: [l * m, batch, complex] (b_in**2, nbatch, 2)\n    :return: [batch, beta, alpha, complex] (nbatch, 2 b_out, 2 * b_out, 2)\n    '
    nbatch = x.size(1)
    wigner = _setup_s2_wigner(b_out, nl=b_in, weighted=for_grad, device=x.device)
    wigner = wigner.view(2 * b_out, -1)
    output = x.new_zeros((nbatch, 2 * b_out, 2 * b_out, 2))
    for l in range(b_in):
        s = slice(l ** 2, l ** 2 + 2 * l + 1)
        out = torch.einsum('mzc,bm->zbmc', (x[s], wigner[:, s]))
        output[:, :, :l + 1] += out[:, :, -l - 1:]
        if l > 0:
            output[:, :, -l:] += out[:, :, :l]
    output = torch.view_as_real(torch.fft.ifft(torch.view_as_complex(output))) * output.size(-2)
    output = output.view(*batch_size, 2 * b_out, 2 * b_out, 2)
    return output


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _setup_s2_wigner(b, nl, weighted, device):
    dss = _setup_s2_fft(b, nl, weighted)
    dss = torch.tensor(dss, dtype=torch.float32, device=device)
    return dss.contiguous()


@lru_cache(maxsize=32)
def _setup_s2_fft(b, nl, weighted):
    betas = (np.arange(2 * b) + 0.5) / (2 * b) * np.pi
    w = quadrature_weights(b) * 2 * b
    assert len(w) == len(betas)
    logging.getLogger('trainer').info('Compute Wigner (only columns): b=%d nbeta=%d nl=%d nspec=%d', b, len(betas), nl, nl ** 2)
    dss = []
    for b, beta in enumerate(betas):
        ds = []
        for l in range(nl):
            d = wigner_d(l, float(beta)).copy()
            d = d[:, l]
            if weighted:
                d *= w[b]
            else:
                d *= 2 * l + 1
            ds.append(d)
        dss.append(np.concatenate(ds))
    dss = np.stack(dss)
    return dss


class S2_fft_real(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, b_out=None):
        ctx.b_out = b_out
        ctx.b_in = x.size(-1) // 2
        return s2_fft(as_complex(x), b_out=ctx.b_out)

    @staticmethod
    def backward(ctx, grad_output):
        return (s2_ifft(grad_output, for_grad=True, b_out=ctx.b_in)[..., 0], None)


class S2_ifft_real(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, b_out=None):
        nspec = x.size(0)
        ctx.b_out = b_out
        ctx.b_in = round(nspec ** 0.5)
        return s2_ifft(x, b_out=ctx.b_out)[..., 0]

    @staticmethod
    def backward(ctx, grad_output):
        return (s2_fft(as_complex(grad_output), for_grad=True, b_out=ctx.b_in), None)


def s2_rft(x, b, grid):
    """
    Real Fourier Transform
    :param x: [..., beta_alpha]
    :param b: output bandwidth signal
    :param grid: tuple of (beta, alpha) tuples
    :return: [l * m, ..., complex]
    """
    F = _setup_s2_ft(b, grid, device_type=x.device.type, device_index=x.device.index)
    assert x.size(-1) == F.size(0)
    sz = x.size()
    x = torch.einsum('ia,afc->fic', (x.view(-1, x.size(-1)), F.clone()))
    x = x.view(-1, *sz[:-1], 2)
    return x


@lru_cache(maxsize=32)
def __setup_s2_ft(b, grid):
    n_spatial = len(grid)
    n_spectral = np.sum([2 * l + 1 for l in range(b)])
    F = np.zeros((n_spatial, n_spectral), dtype=complex)
    for i, (beta, alpha) in enumerate(grid):
        Dmats = [2 * b * wigner_D(l, alpha, beta, 0).conj() for l in range(b)]
        F[i] = np.hstack([Dmats[l][:, l] for l in range(b)])
    F = F.view('float').reshape((-1, n_spectral, 2))
    return F


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _setup_s2_ft(b, grid, device_type, device_index):
    F = __setup_s2_ft(b, grid)
    F = torch.tensor(F.astype(np.float32), dtype=torch.float32, device=torch.device(device_type, device_index))
    return F


def s2_mm(x, y):
    """
    :param x: [l * m,     batch,      feature_in,  complex]
    :param y: [l * m,     feature_in, feature_out, complex]
    :return:  [l * m * n, batch,      feature_out, complex]
    """
    assert y.size(3) == 2
    assert x.size(3) == 2
    nbatch = x.size(1)
    nfeature_in = x.size(2)
    nfeature_out = y.size(2)
    assert y.size(1) == nfeature_in
    nspec = x.size(0)
    assert y.size(0) == nspec
    nl = round(nspec ** 0.5)
    Fz_list = []
    begin = 0
    for l in range(nl):
        L = 2 * l + 1
        size = L
        Fx = x[begin:begin + size]
        Fy = y[begin:begin + size]
        Fx = Fx.view(L * nbatch, nfeature_in, 2)
        Fy = Fy.transpose(0, 1)
        Fy = Fy.contiguous()
        Fy = Fy.view(nfeature_in, L * nfeature_out, 2)
        Fz = complex_mm(Fx, Fy, conj_y=True)
        Fz = Fz.view(L, nbatch, L, nfeature_out, 2)
        Fz = Fz.transpose(1, 2)
        Fz = Fz.contiguous()
        Fz = Fz.view(L * L, nbatch, nfeature_out, 2)
        Fz_list.append(Fz)
        begin += size
    z = torch.cat(Fz_list, 0)
    return z
