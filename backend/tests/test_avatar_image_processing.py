"""Avatar images are decoded from untrusted uploads; exercise the real Pillow paths."""

import io
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.utils.images import MAX_SIZE, process_avatar, validate_image

EXIF_ORIENTATION = 0x0112


def _write(tmp_path: Path, name: str, img: Image.Image, fmt: str, **kwargs) -> str:
    path = tmp_path / name
    img.save(path, format=fmt, **kwargs)
    return str(path)


@pytest.mark.parametrize(
    ("name", "mode", "fmt"),
    [("a.png", "RGB", "PNG"), ("a.jpg", "RGB", "JPEG"), ("a.webp", "RGB", "WEBP")],
)
def test_validate_accepts_real_images(tmp_path, name, mode, fmt):
    path = _write(tmp_path, name, Image.new(mode, (64, 48), (10, 120, 200)), fmt)
    assert validate_image(path) == (True, None)


def test_validate_rejects_gif(tmp_path):
    path = _write(tmp_path, "a.gif", Image.new("P", (8, 8)), "GIF")
    ok, error = validate_image(path)
    assert not ok
    assert "GIF" in error


def test_validate_rejects_non_image_and_truncated_bytes(tmp_path):
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not an image at all")
    assert validate_image(str(junk))[0] is False

    buf = io.BytesIO()
    Image.new("RGB", (256, 256), (200, 30, 30)).save(buf, format="PNG")
    cut = tmp_path / "cut.png"
    cut.write_bytes(buf.getvalue()[: len(buf.getvalue()) // 2])
    assert validate_image(str(cut))[0] is False


def test_process_avatar_downsizes_and_keeps_aspect(tmp_path):
    src = _write(tmp_path, "big.png", Image.new("RGB", (2048, 1024), (1, 2, 3)), "PNG")
    out = tmp_path / "out.png"
    process_avatar(src, str(out))
    with Image.open(out) as result:
        assert result.size == (MAX_SIZE, MAX_SIZE // 2)


@pytest.mark.parametrize("mode", ["RGBA", "P", "CMYK", "LA"])
def test_process_avatar_converts_modes_to_rgb(tmp_path, mode):
    base = Image.new("RGB", (40, 40), (255, 0, 0)).convert(mode)
    fmt = "JPEG" if mode == "CMYK" else "PNG"
    src = _write(tmp_path, f"in.{fmt.lower()}", base, fmt)
    out = tmp_path / "out.jpg"
    process_avatar(src, str(out))
    with Image.open(out) as result:
        assert result.mode == "RGB"
        assert result.format == "JPEG"


def test_process_avatar_flattens_alpha_on_white(tmp_path):
    src = _write(tmp_path, "t.png", Image.new("RGBA", (16, 16), (0, 0, 0, 0)), "PNG")
    out = tmp_path / "out.png"
    process_avatar(src, str(out))
    with Image.open(out) as result:
        assert result.getpixel((8, 8)) == (255, 255, 255)


def _marker_image() -> Image.Image:
    img = Image.new("RGB", (60, 30), (255, 255, 255))
    for x in range(10):
        for y in range(10):
            img.putpixel((x, y), (255, 0, 0))
    return img


def _is_red(pixel) -> bool:
    return pixel[0] > 180 and pixel[1] < 90 and pixel[2] < 90


@pytest.mark.parametrize(
    ("orientation", "size", "marker_corner"),
    [
        (1, (60, 30), "top-left"),
        (3, (60, 30), "bottom-right"),
        (6, (30, 60), "top-right"),
        (8, (30, 60), "bottom-left"),
    ],
)
def test_process_avatar_applies_exif_orientation(tmp_path, orientation, size, marker_corner):
    exif = Image.Exif()
    exif[EXIF_ORIENTATION] = orientation
    src = _write(tmp_path, "o.jpg", _marker_image(), "JPEG", exif=exif, quality=100, subsampling=0)
    out = tmp_path / "out.png"
    process_avatar(src, str(out))
    with Image.open(out) as result:
        assert result.size == size
        w, h = result.size
        corners = {
            "top-left": (3, 3),
            "top-right": (w - 4, 3),
            "bottom-left": (3, h - 4),
            "bottom-right": (w - 4, h - 4),
        }
        for name, xy in corners.items():
            assert _is_red(result.getpixel(xy)) == (name == marker_corner), name


def test_process_avatar_writes_webp(tmp_path):
    src = _write(tmp_path, "in.png", Image.new("RGB", (32, 32), (5, 5, 5)), "PNG")
    out = tmp_path / "out.webp"
    process_avatar(src, str(out))
    with Image.open(out) as result:
        assert result.format == "WEBP"
