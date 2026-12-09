"""End-to-end integration test: from a simulated interferogram to the block length.

Each case forms an interferogram with the layered simulator (every parameter is written
below), reads the fringe fraction with the sinusoidal profile fit, and resolves the length
from the nominal by the excess-fraction method. The true length differs from the nominal
by a real deviation, so the test checks the choice of the integer order as well as the
reading. The simulator applies the wavelength directly to the optical phase (no air
index), so the wavelength given is the wavelength in the medium and the true fraction is
``frac(2 L / lambda)`` at the block centre.

The scene: 512 x 512 px over a 25 mm field; a 9 mm x 40 mm block centred on it (a vertical
strip, columns ~166-346); 8 fringes along y; a uniform beam with visibility 0.9 and a 0.5 px
point-spread function; the noise chain of the bench camera (Thorlabs CS505MU: 12 bit, full
well 10000 e-, read noise 2.5 e-), with a fixed seed. The platen is read left of the block
and the block inside it, over the same rows.
"""
import pytest

from interflib.dimensional.excess_fraction import GaugeBlockLength
from interflib.fringe.profile_fit import FringeFractionMeasurement
from interflib.simulation import Illumination, PhaseModel, SceneGeometry, SensorModel, synthesize_interferogram

ROI_PLATEN = (60, 452, 40, 130)    # (y1, y2, x1, x2)
ROI_BLOCK = (60, 452, 220, 300)
RED, GREEN = 632.9905846, 543.4    # nm, in the medium

# nominal length (mm), true deviation from it (nm), wavelength (nm). Every deviation is
# below a quarter wave (158 nm in red, 136 nm in green), the limit of the nominal resolver.
CASES = [
    (10.0, 73.0, RED),
    (100.0, -120.0, RED),
    (2.0, 51.0, GREEN),
    (25.0, -96.0, GREEN),
]


def _scene(length_nm, wavelength_nm, seed=0):
    geometry = SceneGeometry(resolution=512, fov_mm=25.0, block_width_mm=9.0, block_height_mm=40.0)
    phase = PhaseModel(wavelength_nm=wavelength_nm, central_length_nm=length_nm, fringes_x=0.0, fringes_y=8.0)
    illumination = Illumination(background=0.5, beam_waist_frac=1e6, vignette=0.0, visibility=0.9,
                                visibility_falloff=0.0, psf_sigma_px=0.5)
    return synthesize_interferogram(geometry, phase, illumination, SensorModel.cs505mu(), seed=seed)


def _gap(a, b):
    return abs((a - b + 0.5) % 1.0 - 0.5)


@pytest.mark.parametrize("nominal_mm, deviation_nm, wavelength_nm", CASES)
def test_end_to_end_recovers_length(nominal_mm, deviation_nm, wavelength_nm):
    true_length = nominal_mm * 1e6 + deviation_nm
    sim = _scene(true_length, wavelength_nm)

    fraction = FringeFractionMeasurement(sim.image, ROI_PLATEN, ROI_BLOCK).measure(
        period_guess=512 / 8).fringe_fraction
    assert _gap(fraction, sim.fraction_truth) < 1e-3

    solution = GaugeBlockLength(wavelength=wavelength_nm, nominal_length=nominal_mm * 1e6, cte=11.5e-6,
                                temp_c=20.0, fringe_fraction=fraction).solve()
    assert solution.length == pytest.approx(true_length, abs=0.3)        # 1e-3 fringe is 0.27-0.32 nm
    assert solution.length_dev == pytest.approx(deviation_nm, abs=0.3)
