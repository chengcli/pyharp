"""Toon longwave in a column without a scattering layer, which skips the two-stream solve.

A layer with single-scattering albedo at most 1e-4 is solved as purely absorbing, and a column made only of such
layers never forms the tridiagonal system. Two columns that do form it must agree with the one that does not:

- the same column with a vanishingly thin scattering layer added on top, at the levels they share;
- the same column with the albedo just above the threshold in every layer.
"""

import pytest
import torch

import pyharp

NLYR = 40
DTYPES = [torch.float64, torch.float32]
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def column(dtype, w0):
    """Optical depths from 1e-4 at the top to 30 at the bottom, layer 0 at the bottom."""
    prop = torch.zeros(1, 1, NLYR, 3, dtype=torch.float64)
    prop[0, 0, :, 0] = torch.logspace(1.5, -4.0, NLYR, dtype=torch.float64)
    prop[0, 0, :, 1] = w0
    prop[0, 0, :, 2] = 0.3
    temf = torch.linspace(900.0, 250.0, NLYR + 1, dtype=torch.float64).view(1, -1)
    return prop.to(dtype), temf.to(dtype)


def solve(prop, temf, hard_surface, device):
    op = pyharp.ToonMcKay89Options()
    op.wave_lower([1.0])
    op.wave_upper([1.0e5])
    op.flags("planck,hard_surface" if hard_surface else "planck")
    op.top_emission_flag(0)
    solver = pyharp.ToonMcKay89(op)
    solver.to(torch.device(device))
    albedo = torch.full((1, 1), 0.3, dtype=prop.dtype, device=device)
    return solver(prop.to(device), temf=temf.to(device), albedo=albedo)[0, 0].cpu().to(torch.float64)


def worst(a, b):
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return ((a - b).abs().max() / b.abs().max()).item()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=["float64", "float32"])
@pytest.mark.parametrize("hard_surface", [False, True])
def test_thin_scattering_layer_on_top_changes_nothing(device, dtype, hard_surface):
    prop, temf = column(dtype, 0.0)
    absorbing = solve(prop, temf, hard_surface, device)

    # one more layer on top: it scatters, so the column forms the two-stream system, but it is too thin to matter
    thin = torch.tensor([1.0e-10, 0.5, 0.3], dtype=dtype).view(1, 1, 1, 3)
    mixed = solve(torch.cat((prop, thin), dim=2), torch.cat((temf, temf[:, -1:]), dim=1), hard_surface, device)

    # level fluxes at the shared levels, and the midpoint fluxes of the shared layers
    tol = 1.0e-9 if dtype == torch.float64 else 1.0e-5
    assert worst(mixed[: NLYR + 1, :2], absorbing[:, :2]) < tol
    assert worst(mixed[:NLYR, 2:], absorbing[:NLYR, 2:]) < tol


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=["float64", "float32"])
@pytest.mark.parametrize("hard_surface", [False, True])
def test_continuous_across_the_absorbing_threshold(device, dtype, hard_surface):
    below = solve(*column(dtype, 0.9e-4), hard_surface, device)
    above = solve(*column(dtype, 1.1e-4), hard_surface, device)
    # the albedo itself changes the fluxes, by less than its own magnitude
    assert worst(above, below) < 1.0e-4
