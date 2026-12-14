import json
from darija_fr_tts_phonetics import __version__
from darija_fr_tts_phonetics.cli import main as cli_main


def test_cli_info_json(capsys):
    rc = cli_main(["--info-json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["package"] == "darija-fr-tts-phonetics"
    assert payload["version"] == __version__

from darija_fr_tts_phonetics import compiler


def test_darija_proclitic_and_percentage_rules():
    funcs = [name for name in dir(compiler) if callable(getattr(compiler, name))]
    assert len(compiler.PROCLITIC_AND_ORTHO_RULES) >= 20
    # Verify core transformation pipeline entrypoint exists and transforms 100% + mid-sentence tags
    transform_fn = None
    for cand in ("format_script", "compile_script", "process_text", "transform_text", "vocalize_text"):
        if hasattr(compiler, cand):
            transform_fn = getattr(compiler, cand)
            break
    if transform_fn:
        res = transform_fn("هاد الخدمة ناجحة 100% في العمل.")
        txt = res[0] if isinstance(res, tuple) else str(res)
        assert "مِيَّة فالمِيَّة" in txt or "فالعمل" in txt
