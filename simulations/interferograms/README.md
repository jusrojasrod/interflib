# Legacy simulated interferograms

These eight PNG files (2400 x 2400 px, 8 bit) come from the simulator of the original
prototype, which predates `interflib.simulation`. Only the block length and the wavelength
written in each file name are known; the other parameters used to form them (field, block
size, fringe count, illumination, noise) were not recorded. That earlier simulator was also
a factor of two off in the fringe count (see `tests/test_simulation.py`).

They are kept because the exploration notebooks and the `select_roi` tool page use them as
sample images. The test suite does not use them: `tests/test_end_to_end.py` forms its
interferograms with the current simulator, with every parameter written in the test.
