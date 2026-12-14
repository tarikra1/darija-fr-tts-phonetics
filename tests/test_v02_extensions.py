from darija_fr_tts_phonetics.v2_extensions import apply_custom_glossary, measure_phonetic_hygiene


def test_custom_glossary_and_hygiene():
    raw = "فهاد التطبيق غادي تخلص بـ QR بكل سهولة"
    out = apply_custom_glossary(raw, {"QR": "كْيُو آرْ"})
    assert "كْيُو آرْ" in out
    metrics = measure_phonetic_hygiene(out)
    assert metrics["hygienic"] is True
    assert metrics["diacritic_marks"] >= 3
