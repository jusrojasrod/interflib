"""Image loading: native bit depth, grayscale collapse, non-ASCII paths and bad files."""
import cv2
import numpy as np
import pytest

from interflib.io.images import load_image


def _write(path, img):
    ok, buffer = cv2.imencode(path.suffix, img)
    assert ok
    buffer.tofile(path)          # numpy writes non-ASCII paths that cv2.imwrite mishandles on Windows


def _frame(dtype, high):
    y, x = np.mgrid[0:48, 0:64]
    return ((np.cos(2 * np.pi * y / 12.0) + 1) / 2 * high + x).astype(dtype)


@pytest.mark.parametrize("suffix", [".tif", ".png"])
def test_a_12_bit_frame_in_a_16_bit_file_keeps_every_count(tmp_path, suffix):
    frame = _frame(np.uint16, 4000)                       # a 12-bit CMOS frame, values up to 4063
    path = tmp_path / f"frame{suffix}"
    _write(path, frame)
    img = load_image(path)
    assert img.dtype == np.uint16
    np.testing.assert_array_equal(img, frame)


def test_an_8_bit_file_stays_8_bit(tmp_path):
    frame = _frame(np.uint8, 180)
    path = tmp_path / "frame.png"
    _write(path, frame)
    img = load_image(path)
    assert img.dtype == np.uint8
    np.testing.assert_array_equal(img, frame)


def test_a_path_with_accents_is_read(tmp_path):
    folder = tmp_path / "medición_bloque_ñ"
    folder.mkdir()
    frame = _frame(np.uint16, 4000)
    _write(folder / "cuadro.tif", frame)
    np.testing.assert_array_equal(load_image(folder / "cuadro.tif"), frame)


@pytest.mark.parametrize("channels, code", [(3, cv2.COLOR_GRAY2BGR), (4, cv2.COLOR_GRAY2BGRA)])
def test_a_colour_file_of_equal_channels_collapses_to_the_same_gray(tmp_path, channels, code):
    gray = _frame(np.uint16, 4000)
    colour = cv2.cvtColor(gray, code)
    assert colour.shape[2] == channels
    path = tmp_path / "colour.png"
    _write(path, colour)
    img = load_image(path)
    assert img.ndim == 2 and img.dtype == np.uint16
    assert np.max(np.abs(img.astype(int) - gray.astype(int))) <= 1      # rounding of the weighted sum


def test_a_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.tif")


def test_a_file_that_is_not_an_image_raises(tmp_path):
    path = tmp_path / "notes.tif"
    path.write_text("not an image", encoding="utf-8")
    with pytest.raises(ValueError, match="could not be decoded"):
        load_image(path)
