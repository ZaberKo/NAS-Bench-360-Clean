"""S2CNN convolution, integration, and transforms on SO(3)."""

import logging
import math
import warnings
from functools import lru_cache

import numpy as np
import torch
from torch.nn import Module, Parameter

from spherical_math import complex_mm, quadrature_weights, wigner_d, wigner_D


class SO3Convolution(Module):

    def __init__(self, nfeature_in, nfeature_out, b_in, b_out, grid):
        """
        :param nfeature_in: number of input features
        :param nfeature_out: number of output features
        :param b_in: input bandwidth (precision of the input SOFT grid)
        :param b_out: output bandwidth
        :param grid: points of the SO(3) group defining the kernel, tuple of (beta, alpha, gamma)'s
        """
        super(SO3Convolution, self).__init__()
        self.nfeature_in = nfeature_in
        self.nfeature_out = nfeature_out
        self.b_in = b_in
        self.b_out = b_out
        self.grid = grid
        self.kernel = Parameter(torch.empty(nfeature_in, nfeature_out, len(grid)).uniform_(-1, 1))
        self.bias = Parameter(torch.zeros(1, nfeature_out, 1, 1, 1))
        self.scaling = 1.0 / math.sqrt(len(self.grid) * self.nfeature_in * self.b_out ** 3.0 / self.b_in ** 3.0)

    def forward(self, x):
        """
        :x:      [batch, feature_in,  beta, alpha, gamma]
        :return: [batch, feature_out, beta, alpha, gamma]
        """
        assert x.size(1) == self.nfeature_in
        assert x.size(2) == 2 * self.b_in
        assert x.size(3) == 2 * self.b_in
        assert x.size(4) == 2 * self.b_in
        x = SO3_fft_real.apply(x, self.b_out)
        y = so3_rft(self.kernel * self.scaling, self.b_out, self.grid)
        assert x.size(0) == y.size(0)
        assert x.size(2) == y.size(1)
        z = so3_mm(x, y)
        assert z.size(0) == x.size(0)
        assert z.size(1) == x.size(1)
        assert z.size(2) == y.size(2)
        z = SO3_ifft_real.apply(z)
        z = z + self.bias
        return z


class SO3Shortcut(Module):
    """
    Useful for ResNet
    """

    def __init__(self, nfeature_in, nfeature_out, b_in, b_out):
        super(SO3Shortcut, self).__init__()
        assert b_out <= b_in
        if nfeature_in != nfeature_out or b_in != b_out:
            self.conv = SO3Convolution(nfeature_in=nfeature_in, nfeature_out=nfeature_out, b_in=b_in, b_out=b_out, grid=((0, 0, 0),))
        else:
            self.conv = None

    def forward(self, x):
        """
        :x:      [batch, feature_in,  beta, alpha, gamma]
        :return: [batch, feature_out, beta, alpha, gamma]
        """
        if self.conv is not None:
            return self.conv(x)
        else:
            return x


def so3_integrate(x):
    """
    Integrate a signal on SO(3) using the Haar measure
    
    :param x: [..., beta, alpha, gamma] (..., 2b, 2b, 2b)
    :return y: [...] (...)
    """
    assert x.size(-1) == x.size(-2)
    assert x.size(-2) == x.size(-3)
    b = x.size(-1) // 2
    w = _setup_so3_integrate(b, device_type=x.device.type, device_index=x.device.index)
    x = torch.sum(x, dim=-1).squeeze(-1)
    x = torch.sum(x, dim=-1).squeeze(-1)
    sz = x.size()
    x = x.view(-1, 2 * b)
    w = w.view(2 * b, 1)
    x = torch.mm(x, w).squeeze(-1)
    x = x.view(*sz[:-1])
    return x


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _setup_so3_integrate(b, device_type, device_index):
    return torch.tensor(quadrature_weights(b), dtype=torch.float32, device=torch.device(device_type, device_index))


def so3_near_identity_grid(max_beta=np.pi / 8, max_gamma=2 * np.pi, n_alpha=8, n_beta=3, n_gamma=None):
    """
    :return: rings of rotations around the identity, all points (rotations) in
    a ring are at the same distance from the identity
    size of the kernel = n_alpha * n_beta * n_gamma
    """
    if n_gamma is None:
        n_gamma = n_alpha
    beta = np.arange(start=1, stop=n_beta + 1, dtype=np.float64) * max_beta / n_beta
    alpha = np.linspace(start=0, stop=2 * np.pi, num=n_alpha, endpoint=False)
    pre_gamma = np.linspace(start=-max_gamma, stop=max_gamma, num=n_gamma, endpoint=True)
    B, A, preC = np.meshgrid(beta, alpha, pre_gamma, indexing='ij')
    C = preC - A
    B = B.flatten()
    A = A.flatten()
    C = C.flatten()
    grid = np.stack((B, A, C), axis=1)
    if sum(grid[:, 0] == 0) > 1:
        warnings.warn('Gimbal lock: beta take value 0 in the grid')
    return tuple((tuple(bac) for bac in grid))


def so3_equatorial_grid(max_beta=0, max_gamma=np.pi / 8, n_alpha=32, n_beta=1, n_gamma=2):
    """
    :return: rings of rotations around the equator.
    size of the kernel = n_alpha * n_beta * n_gamma
    """
    beta = np.linspace(start=np.pi / 2 - max_beta, stop=np.pi / 2 + max_beta, num=n_beta, endpoint=True)
    alpha = np.linspace(start=0, stop=2 * np.pi, num=n_alpha, endpoint=False)
    gamma = np.linspace(start=-max_gamma, stop=max_gamma, num=n_gamma, endpoint=True)
    B, A, C = np.meshgrid(beta, alpha, gamma, indexing='ij')
    B = B.flatten()
    A = A.flatten()
    C = C.flatten()
    grid = np.stack((B, A, C), axis=1)
    if sum(grid[:, 0] == 0) > 1:
        warnings.warn('Gimbal lock: beta take value 0 in the grid')
    return tuple((tuple(bac) for bac in grid))


def so3_soft_grid(b):
    beta = (np.arange(2 * b) + 0.5) / (2 * b) * np.pi
    alpha = gamma = np.linspace(start=0, stop=2 * np.pi, num=2 * b, endpoint=False)
    B, A, C = np.meshgrid(beta, alpha, gamma, indexing='ij')
    B = B.flatten()
    A = A.flatten()
    C = C.flatten()
    grid = np.stack((B, A, C), axis=1)
    return tuple((tuple(bac) for bac in grid))


def so3_fft(x, for_grad=False, b_out=None):
    """
    :param x: [..., beta, alpha, gamma, complex]
    :return: [l * m * n, ..., complex]
    """
    assert x.size(-1) == 2, x.size()
    b_in = x.size(-2) // 2
    assert x.size(-2) == 2 * b_in
    assert x.size(-3) == 2 * b_in
    assert x.size(-4) == 2 * b_in
    if b_out is None:
        b_out = b_in
    batch_size = x.size()[:-4]
    x = x.view(-1, 2 * b_in, 2 * b_in, 2 * b_in, 2)
    '\n    :param x: [batch, beta, alpha, gamma, complex] (nbatch, 2 b_in, 2 b_in, 2 b_in, 2)\n    :return: [l * m * n, batch, complex] (b_out (4 b_out**2 - 1) // 3, nbatch, 2)\n    '
    nspec = b_out * (4 * b_out ** 2 - 1) // 3
    nbatch = x.size(0)
    wigner = _setup_so3_wigner(b_in, nl=b_out, weighted=not for_grad, device=x.device)
    x = torch.view_as_real(torch.fft.fftn(torch.view_as_complex(x), dim=[2, 3]))
    output = x.new_empty((nspec, nbatch, 2))
    if b_in < b_out:
        output.fill_(0)
    for l in range(b_out):
        s = slice(l * (4 * l ** 2 - 1) // 3, l * (4 * l ** 2 - 1) // 3 + (2 * l + 1) ** 2)
        l1 = min(l, b_in - 1)
        xx = x.new_zeros((x.size(0), x.size(1), 2 * l + 1, 2 * l + 1, 2))
        xx[:, :, l:l + l1 + 1, l:l + l1 + 1] = x[:, :, :l1 + 1, :l1 + 1]
        if l1 > 0:
            xx[:, :, l - l1:l, l:l + l1 + 1] = x[:, :, -l1:, :l1 + 1]
            xx[:, :, l:l + l1 + 1, l - l1:l] = x[:, :, :l1 + 1, -l1:]
            xx[:, :, l - l1:l, l - l1:l] = x[:, :, -l1:, -l1:]
        out = torch.einsum('bmn,zbmnc->mnzc', (wigner[:, s].view(-1, 2 * l + 1, 2 * l + 1), xx))
        output[s] = out.view((2 * l + 1) ** 2, -1, 2)
    output = output.view(-1, *batch_size, 2)
    return output


def so3_rfft(x, for_grad=False, b_out=None):
    """
    :param x: [..., beta, alpha, gamma]
    :return: [l * m * n, ..., complex]
    """
    b_in = x.size(-1) // 2
    assert x.size(-1) == 2 * b_in
    assert x.size(-2) == 2 * b_in
    assert x.size(-3) == 2 * b_in
    if b_out is None:
        b_out = b_in
    batch_size = x.size()[:-3]
    x = x.contiguous().view(-1, 2 * b_in, 2 * b_in, 2 * b_in)
    '\n    :param x: [batch, beta, alpha, gamma] (nbatch, 2 b_in, 2 b_in, 2 b_in)\n    :return: [l * m * n, batch, complex] (b_out (4 b_out**2 - 1) // 3, nbatch, 2)\n    '
    nspec = b_out * (4 * b_out ** 2 - 1) // 3
    nbatch = x.size(0)
    wigner = _setup_so3_wigner(b_in, nl=b_out, weighted=not for_grad, device=x.device)
    output = x.new_empty((nspec, nbatch, 2))
    x = torch.view_as_real(torch.fft.fftn(x, dim=(2, 3)))
    if b_in < b_out:
        output.fill_(0)
    for l in range(b_out):
        s = slice(l * (4 * l ** 2 - 1) // 3, l * (4 * l ** 2 - 1) // 3 + (2 * l + 1) ** 2)
        l1 = min(l, b_in - 1)
        xx = x.new_zeros((x.size(0), x.size(1), 2 * l + 1, 2 * l + 1, 2))
        xx[:, :, l:l + l1 + 1, l:l + l1 + 1] = x[:, :, :l1 + 1, :l1 + 1]
        if l1 > 0:
            xx[:, :, l - l1:l, l:l + l1 + 1] = x[:, :, -l1:, :l1 + 1]
            xx[:, :, l:l + l1 + 1, l - l1:l] = x[:, :, :l1 + 1, -l1:]
            xx[:, :, l - l1:l, l - l1:l] = x[:, :, -l1:, -l1:]
        out = torch.einsum('bmn,zbmnc->mnzc', (wigner[:, s].view(-1, 2 * l + 1, 2 * l + 1), xx))
        output[s] = out.view((2 * l + 1) ** 2, -1, 2)
    output = output.view(-1, *batch_size, 2)
    return output


def so3_ifft(x, for_grad=False, b_out=None):
    """
    :param x: [l * m * n, ..., complex]
    """
    assert x.size(-1) == 2
    nspec = x.size(0)
    b_in = round((3 / 4 * nspec) ** (1 / 3))
    assert nspec == b_in * (4 * b_in ** 2 - 1) // 3
    if b_out is None:
        b_out = b_in
    batch_size = x.size()[1:-1]
    x = x.view(nspec, -1, 2)
    '\n    :param x: [l * m * n, batch, complex] (b_in (4 b_in**2 - 1) // 3, nbatch, 2)\n    :return: [batch, beta, alpha, gamma, complex] (nbatch, 2 b_out, 2 b_out, 2 b_out, 2)\n    '
    nbatch = x.size(1)
    wigner = _setup_so3_wigner(b_out, nl=b_in, weighted=for_grad, device=x.device)
    output = x.new_empty((nbatch, 2 * b_out, 2 * b_out, 2 * b_out, 2))
    output.fill_(0)
    for l in range(min(b_in, b_out)):
        s = slice(l * (4 * l ** 2 - 1) // 3, l * (4 * l ** 2 - 1) // 3 + (2 * l + 1) ** 2)
        out = torch.einsum('mnzc,bmn->zbmnc', (x[s].view(2 * l + 1, 2 * l + 1, -1, 2), wigner[:, s].view(-1, 2 * l + 1, 2 * l + 1)))
        l1 = min(l, b_out - 1)
        output[:, :, :l1 + 1, :l1 + 1] += out[:, :, l:l + l1 + 1, l:l + l1 + 1]
        if l > 0:
            output[:, :, -l1:, :l1 + 1] += out[:, :, l - l1:l, l:l + l1 + 1]
            output[:, :, :l1 + 1, -l1:] += out[:, :, l:l + l1 + 1, l - l1:l]
            output[:, :, -l1:, -l1:] += out[:, :, l - l1:l, l - l1:l]
    output = torch.view_as_real(torch.fft.ifftn(torch.view_as_complex(output), dim=[2, 3])) * output.size(-2) ** 2
    output = output.view(*batch_size, 2 * b_out, 2 * b_out, 2 * b_out, 2)
    return output


def so3_rifft(x, for_grad=False, b_out=None):
    """
    :param x: [l * m * n, ..., complex]
    """
    assert x.size(-1) == 2
    nspec = x.size(0)
    b_in = round((3 / 4 * nspec) ** (1 / 3))
    assert nspec == b_in * (4 * b_in ** 2 - 1) // 3
    if b_out is None:
        b_out = b_in
    batch_size = x.size()[1:-1]
    x = x.view(nspec, -1, 2)
    '\n    :param x: [l * m * n, batch, complex] (b_in (4 b_in**2 - 1) // 3, nbatch, 2)\n    :return: [batch, beta, alpha, gamma] (nbatch, 2 b_out, 2 b_out, 2 b_out)\n    '
    nbatch = x.size(1)
    wigner = _setup_so3_wigner(b_out, nl=b_in, weighted=for_grad, device=x.device)
    output = x.new_empty((nbatch, 2 * b_out, 2 * b_out, 2 * b_out, 2))
    output.fill_(0)
    for l in range(min(b_in, b_out)):
        s = slice(l * (4 * l ** 2 - 1) // 3, l * (4 * l ** 2 - 1) // 3 + (2 * l + 1) ** 2)
        out = torch.einsum('mnzc,bmn->zbmnc', (x[s].view(2 * l + 1, 2 * l + 1, -1, 2), wigner[:, s].view(-1, 2 * l + 1, 2 * l + 1)))
        l1 = min(l, b_out - 1)
        output[:, :, :l1 + 1, :l1 + 1] += out[:, :, l:l + l1 + 1, l:l + l1 + 1]
        if l > 0:
            output[:, :, -l1:, :l1 + 1] += out[:, :, l - l1:l, l:l + l1 + 1]
            output[:, :, :l1 + 1, -l1:] += out[:, :, l:l + l1 + 1, l - l1:l]
            output[:, :, -l1:, -l1:] += out[:, :, l - l1:l, l - l1:l]
    output = torch.view_as_real(torch.fft.ifftn(torch.view_as_complex(output), dim=[2, 3])) * output.size(-2) ** 2
    output = output[..., 0]
    output = output.contiguous()
    output = output.view(*batch_size, 2 * b_out, 2 * b_out, 2 * b_out)
    return output


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _setup_so3_wigner(b, nl, weighted, device):
    dss = _setup_so3_fft(b, nl, weighted)
    dss = torch.tensor(dss, dtype=torch.float32, device=device)
    return dss.contiguous()


@lru_cache(maxsize=32)
def _setup_so3_fft(b, nl, weighted):
    betas = (np.arange(2 * b) + 0.5) / (2 * b) * np.pi
    w = quadrature_weights(b)
    assert len(w) == len(betas)
    logging.getLogger('trainer').info(
        'Compute Wigner: b=%d nbeta=%d nl=%d nspec=%d',
        b, len(betas), nl, nl * (4 * nl ** 2 - 1) // 3,
    )
    dss = []
    for b, beta in enumerate(betas):
        ds = []
        for l in range(nl):
            d = wigner_d(l, float(beta)).copy()
            d = d.reshape(((2 * l + 1) ** 2,))
            if weighted:
                d *= w[b]
            else:
                d *= 2 * l + 1
            ds.append(d)
        ds = np.concatenate(ds)
        dss.append(ds)
    dss = np.stack(dss)
    return dss


class SO3_fft_real(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, b_out=None):
        ctx.b_out = b_out
        ctx.b_in = x.size(-1) // 2
        return so3_rfft(x, b_out=ctx.b_out)

    @staticmethod
    def backward(self, grad_output):
        return (so3_ifft(grad_output, for_grad=True, b_out=self.b_in)[..., 0], None)


class SO3_ifft_real(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, b_out=None):
        nspec = x.size(0)
        ctx.b_out = b_out
        ctx.b_in = round((3 / 4 * nspec) ** (1 / 3))
        return so3_rifft(x, b_out=ctx.b_out)

    @staticmethod
    def backward(ctx, grad_output):
        return (so3_rfft(grad_output, for_grad=True, b_out=ctx.b_in), None)


def so3_rft(x, b, grid):
    """
    Real Fourier Transform
    :param x: [..., beta_alpha_gamma]
    :param b: output bandwidth signal
    :param grid: tuple of (beta, alpha, gamma) tuples
    :return: [l * m * n, ..., complex]
    """
    F = _setup_so3_ft(b, grid, device_type=x.device.type, device_index=x.device.index)
    assert x.size(-1) == F.size(0)
    sz = x.size()
    x = torch.einsum('ia,afc->fic', (x.view(-1, x.size(-1)), F.clone()))
    x = x.view(-1, *sz[:-1], 2)
    return x


@lru_cache(maxsize=32)
def __setup_so3_ft(b, grid):
    n_spatial = len(grid)
    n_spectral = np.sum([(2 * l + 1) ** 2 for l in range(b)])
    F = np.zeros((n_spatial, n_spectral), dtype=complex)
    for i, (beta, alpha, gamma) in enumerate(grid):
        Dmats = [wigner_D(l, alpha, beta, gamma).conj() for l in range(b)]
        F[i] = np.hstack([Dl.flatten() for Dl in Dmats])
    F = F.view('float').reshape((-1, n_spectral, 2))
    return F


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _setup_so3_ft(b, grid, device_type, device_index):
    F = __setup_so3_ft(b, grid)
    F = torch.tensor(F.astype(np.float32), dtype=torch.float32, device=torch.device(device_type, device_index))
    return F


def so3_mm(x, y):
    """
    :param x: [l * m * n,   batch,    feature_in,  complex]
    :param y: [l * m * n, feature_in, feature_out, complex]
    :return:  [l * m * n,   batch,    feature_out, complex]
    """
    assert y.size(3) == 2
    assert x.size(3) == 2
    nbatch = x.size(1)
    nfeature_in = x.size(2)
    nfeature_out = y.size(2)
    assert y.size(1) == nfeature_in
    nspec = x.size(0)
    assert y.size(0) == nspec
    nl = math.ceil((3 / 4 * nspec) ** (1 / 3))
    assert nspec == nl * (4 * nl ** 2 - 1) // 3
    Fz_list = []
    begin = 0
    for l in range(nl):
        L = 2 * l + 1
        size = L ** 2
        Fx = x[begin:begin + size]
        Fy = y[begin:begin + size]
        Fx = Fx.view(L, L, nbatch, nfeature_in, 2)
        Fx = Fx.transpose(0, 1)
        Fx = Fx.transpose(0, 2)
        Fx = Fx.transpose(2, 3)
        Fx = Fx.contiguous()
        Fx = Fx.view(nbatch * L, nfeature_in * L, 2)
        Fy = Fy.view(L, L, nfeature_in, nfeature_out, 2)
        Fy = Fy.transpose(0, 2)
        Fy = Fy.contiguous()
        Fy = Fy.view(nfeature_in * L, L * nfeature_out, 2)
        Fz = complex_mm(Fx, Fy, conj_y=True)
        Fz = Fz.view(nbatch, L * L, nfeature_out, 2)
        Fz = Fz.transpose(0, 1)
        Fz_list.append(Fz)
        begin += size
    z = torch.cat(Fz_list, 0)
    return z
