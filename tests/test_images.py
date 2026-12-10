import io

import pytest
from PIL import Image

from app.lens.images import ImageError, clean_label, prepare_image
from conftest import make_image

MB = 1024 * 1024


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_accepted_formats_come_back_as_jpeg(fmt):
    out = prepare_image(make_image(fmt), 4 * MB)
    assert Image.open(io.BytesIO(out)).format == "JPEG"


def test_exif_metadata_is_removed():
    src = make_image(exif=True)
    assert Image.open(io.BytesIO(src)).getexif()  # the test image really has EXIF
    out = prepare_image(src, 4 * MB)
    assert not Image.open(io.BytesIO(out)).getexif()


def test_large_images_are_shrunk():
    out = prepare_image(make_image(size=(3000, 2000)), 8 * MB)
    assert max(Image.open(io.BytesIO(out)).size) == 1024


def test_too_many_bytes_is_413():
    with pytest.raises(ImageError) as e:
        prepare_image(make_image(), 100)
    assert e.value.status == 413


@pytest.mark.parametrize("data", [b"not an image at all", b"<svg xmlns='http://www.w3.org/2000/svg'/>"])
def test_non_images_are_415(data):
    with pytest.raises(ImageError) as e:
        prepare_image(data, 4 * MB)
    assert e.value.status == 415


def test_gif_is_refused():
    with pytest.raises(ImageError) as e:
        prepare_image(make_image("GIF"), 4 * MB)
    assert e.value.status == 415


def test_empty_upload_is_400():
    with pytest.raises(ImageError) as e:
        prepare_image(b"", 4 * MB)
    assert e.value.status == 400


@pytest.mark.parametrize("raw,clean", [
    ("Cell Phone", "cell phone"),
    ("  cup  ", "cup"),
    ("cup<script>", "cupscript"),
    ("", None),
    (None, None),
    ("1234", None),
    ("a" * 100, "a" * 40),
])
def test_labels_are_cleaned(raw, clean):
    assert clean_label(raw) == clean
