"""The checkpoint zip: unpacking, the wrapping directory, and refusing a zip that escapes its target."""
import tempfile
import zipfile
from pathlib import Path

from cs2 import checkpoint as ck


def _zip(path, members):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)


def test_unpack_flattens_one_wrapping_directory():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _zip(d / "a.zip", {"checkpoint_step400/config.json": "{}",
                           "checkpoint_step400/model.safetensors": "weights"})
        out = d / "out"
        out.mkdir()
        ck._unpack(d / "a.zip", out, log=lambda *a: None)
        assert (out / "config.json").read_text() == "{}"
        assert (out / "model.safetensors").read_text() == "weights"
        assert not (out / "checkpoint_step400").exists()


def test_unpack_keeps_a_flat_zip_flat():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _zip(d / "a.zip", {"config.json": "{}", "model.safetensors": "weights"})
        out = d / "out"
        out.mkdir()
        ck._unpack(d / "a.zip", out, log=lambda *a: None)
        assert (out / "config.json").read_text() == "{}"


def test_unpack_keeps_real_subdirectories():
    # only a single common top level is stripped; a zip with two top levels is written as it is
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _zip(d / "a.zip", {"config.json": "{}", "extra/notes.txt": "hi"})
        out = d / "out"
        out.mkdir()
        ck._unpack(d / "a.zip", out, log=lambda *a: None)
        assert (out / "extra" / "notes.txt").read_text() == "hi"


def test_unpack_refuses_a_path_that_escapes_the_target():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _zip(d / "a.zip", {"../escaped.txt": "no"})
        out = d / "out"
        out.mkdir()
        try:
            ck._unpack(d / "a.zip", out, log=lambda *a: None)
        except RuntimeError as e:
            assert "unsafe path" in str(e)
        else:
            raise AssertionError("an escaping member was extracted")
        assert not (d / "escaped.txt").exists()


def test_unpack_refuses_an_empty_zip():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _zip(d / "a.zip", {})
        try:
            ck._unpack(d / "a.zip", Path(d), log=lambda *a: None)
        except RuntimeError as e:
            assert "empty" in str(e)
        else:
            raise AssertionError("an empty zip was accepted")


def test_a_checkpoint_directory_is_recognised_by_its_contents():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        assert not ck.looks_like_checkpoint(d)
        (d / "config.json").write_text("{}")
        (d / "tokenizer_config.json").write_text("{}")
        assert not ck.looks_like_checkpoint(d)
        assert "weights" in ck._what_is_missing(d)
        (d / "model-00001-of-00002.safetensors").write_text("w")
        assert ck.looks_like_checkpoint(d)
        assert ck._what_is_missing(d) == "nothing"


def test_fetch_without_a_record_says_what_to_do():
    # ZENODO_RECORD is patched, not just passed as "": fetch falls back to the module constant, so a bare
    # record="" would start a real 6 GB download. No test in this suite may touch the network.
    was = ck.ZENODO_RECORD
    ck.ZENODO_RECORD = ""
    try:
        with tempfile.TemporaryDirectory() as d:
            try:
                ck.fetch(Path(d) / "nope", log=lambda *a: None)
            except RuntimeError as e:
                assert "CS2_CHECKPOINT" in str(e)
            else:
                raise AssertionError("fetch with no record should refuse")
    finally:
        ck.ZENODO_RECORD = was


def test_the_published_record_is_configured():
    # the published default, so a fresh clone needs no configuration; checked without contacting Zenodo
    assert ck.ZENODO_RECORD == "25611710"
    assert ck.ZENODO_API.format(record=ck.ZENODO_RECORD).startswith("https://zenodo.org/api/records/")
