from scripts.e2e_live import normalize, wer


def test_wer_ignores_case_and_punctuation_but_keeps_diacritics():
    assert wer("Dobré ráno, vitajte!", "dobré ráno vitajte") == 0.0
    assert wer("reč v reálnom čase", "rec v realnom case") == 0.75


def test_wer_counts_missing_and_extra_words():
    assert wer("one two three four", "one three four five") == 0.5
    assert wer("one two", "") == 1.0
    assert normalize("Hello,  World.") == "hello world"
