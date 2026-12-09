# Calibration workflow

The flowchart follows one calibration from the series of interferograms to the deviation
of the block from its nominal length, with the symbols of ISO 5807: rounded boxes start and
end, parallelograms are inputs and outputs, rectangles are processes, rectangles with side
bars are predefined processes (each one a function of the library), and diamonds are
decisions. The connector `A` joins the two columns.

```{figure} ../images/flowchart.png
:alt: Flowchart of the calibration algorithm, from the series of interferograms to the deviation and its uncertainty

The calibration algorithm. The grey boxes are the corrective actions of each decision; all of them return to an earlier step.
```

## From the series to the fraction

The input is a folder of frames of one burst with its sidecar `<folder>.meta.yaml`, which
holds the air conditions and the vacuum wavelength. `tools/run_calibration.py` stops when
an input is neither in the sidecar nor on the command line, so the series is completed
before anything is computed.

The exposure is checked before the analysis: the fringe peaks must stay below 85 % of the
full scale of the camera, so that no fringe is clipped. This is a check of the acquisition;
`run_calibration` reports the fraction of saturated pixels in the analysis region and warns
above 1 %.

`interflib.fringe.geometry.locate_block` then finds the edge of the block on the mean frame
from the full-field Fourier demodulation, and turns the image so that the edge is vertical
and the platen on the left; `locate_face_centre` places the centre of the measuring face. The
demodulation needs enough fringes across the field, about 20 or more; with too few, or with
no edge line found, `locate_block` raises `ValueError`, and the fringes are set denser
before the series is taken again.

The fraction `F` is read at the centre of the face by Fourier demodulation per column
(`interflib.fringe.fourier.fourier_edge_fraction`), as [Fourier demodulation](fourier.md)
describes; the sine fit and the two-dimensional Fourier reader serve as a cross-check.

## From the fraction to the length

The wavelength in air comes from the vacuum wavelength and the air temperature `t`,
pressure `p` and relative humidity `RH`, by the modified Edlén equation
(`interflib.dimensional.refraction.EdlenRefractiveIndex`, see
[Refractive index of air](air-index.md)).

With one wavelength, the integer order `κ` is resolved from a prior length measured
mechanically (MEFM, `interflib.dimensional.mefm.MonochromaticEFMSolver`). The prior
identifies a single candidate only if its expanded uncertainty is below `λ/4`, a quarter of
the spacing of the candidates; otherwise the solver raises `ValueError`, and a more accurate
prior is needed. The length $L = (\kappa + F)\,\lambda/2$ is then reduced to 20 °C with the
expansion coefficient of the block (see [Exact fractions](exact-fractions.md)), and
[Parity of the reading](parity.md) checks it against `1 − F`.

The last process, the corrections and the uncertainty by the GUM, belongs to the
calibration procedure and is **not implemented** in this version: `interflib.uncertainty`
is still a placeholder. `run_calibration` reports the components of the uncertainty of `F`
that it does compute: the spread between frames, the extrapolation to the edge, the choice
of bands, the position of the face centre and the extension of the platen line.
