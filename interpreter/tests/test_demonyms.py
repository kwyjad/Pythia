# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""A country's adjective names the country, both when the pack has it and when
it does not. The four complaints that bought two second reports in December
2026 are the fixtures."""

from pathlib import Path

import pytest

from interpreter import demonyms, names
from interpreter.validate import check_proper_nouns, find_unsupported_proper_nouns

HS_LIST = Path(__file__).resolve().parents[2] / "horizon_scanner" / "hs_country_list.txt"

DECEMBER = [
    ("attention", "what_the_model_was_reacting_to", "Afghans", "AFG", "Hunger pushed Afghans further into debt."),
    ("worst_calls", "what_went_wrong", "Eritrean", "ERI", "The models read the quiet Eritrean record as safety."),
    ("attention", "what_the_model_was_reacting_to", "Sudanese", "SDN", "The siege cut off Sudanese towns."),
    ("worst_calls", "what_went_wrong", "Eritrean", "ERI", "Almost no weight fell on Eritrean deaths."),
]


def _content(where, field, prose):
    entry = {"question_ids": ["X"], field: prose}
    return {"attention": [entry]} if where == "attention" else {"performance": {where: [entry]}}


@pytest.mark.parametrize("where,field,word,iso3,prose", DECEMBER)
def test_december_complaints_both_ways(where, field, word, iso3, prose):
    content = _content(where, field, prose)
    name = names.country_name(iso3)
    for evidence in (f"grounding on {name} this month", f"{iso3}_ACE_FATALITIES_2026-11"):
        assert check_proper_nouns(content, evidence_text=evidence).detail["n_violations"] == 0
    for text in (prose, prose.replace(word, name)):  # adjective, then noun
        found = check_proper_nouns(
            _content(where, field, text), evidence_text="a pack about Peru, PER_FL_PA_2026-11"
        ).detail["violations"]
        assert len(found) == 1, (text, found)


def test_every_scanned_country_has_its_forms():
    by_name = {v.lower(): k for k, v in names._country_map().items()}
    lines = [ln.strip() for ln in HS_LIST.read_text(encoding="utf-8").splitlines()]
    codes = {
        ln if ln in names.iso3_codes() else by_name.get(ln.lower())
        for ln in lines if ln and not ln.startswith("#")
    }
    assert len(codes) > 100 and None not in codes
    assert not codes - set(demonyms.FORMS)
    for iso3 in codes:
        for form in demonyms._expand(demonyms.FORMS[iso3]):
            assert iso3 in demonyms._codes(form), (iso3, form)


@pytest.mark.parametrize("word,isos", [
    ("Congolese", {"COD", "COG"}), ("Guinean", {"GIN", "GNB", "GNQ"}), ("Burkinabe", {"BFA"}),
    ("Emirati", {"ARE"}), ("Nigerien", {"NER"}), ("Nigerians", {"NGA"}), ("Malagasy", {"MDG"}),
    ("South Sudanese", {"SSD"}), ("Papua New Guinean", {"PNG"}), ("Filipinos", {"PHL"}),
    ("Basotho", {"LSO"}), ("Dominicans", {"DOM", "DMA"}), ("Koreans", {"PRK", "KOR"}),
])
def test_irregular_plural_and_shared_forms(word, isos):
    (_, _, words, codes), = demonyms.mentions(f"Many {word} fled.")
    assert words == word and codes == isos
    for iso3 in isos:
        assert not find_unsupported_proper_nouns(
            f"Many {word} fled.", f"{iso3.lower()}_dr_event_occurrence_2026-11")
    assert find_unsupported_proper_nouns(f"Many {word} fled.", "a pack about peru") == [word]


def test_a_longer_name_is_not_read_as_the_shorter_one():
    assert find_unsupported_proper_nouns("Aid reached South Sudanese towns.", "sudan") == ["South Sudanese"]
    assert find_unsupported_proper_nouns("Aid reached Guinea.", "papua new guinea") == ["Guinea"]
    assert find_unsupported_proper_nouns("Aid reached Oman.", "a woman in peru") == ["Oman"]


def test_regions_and_small_words_are_not_countries():
    text = "Warm water in the Indian Ocean feeds the Lake Chad Basin rains. Let us go by car."
    assert find_unsupported_proper_nouns(text, "peru") == []


def test_a_first_word_that_names_a_country_is_checked():
    assert find_unsupported_proper_nouns("Eritrean troops moved.", "peru") == ["Eritrean"]
