# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Every way the report can name a country, and which country it names.

"Eritrean" names Eritrea as surely as "Eritrea" does. The proper-noun check
read them as unknown words, and in December 2026 it bought two whole second
reports, about USD 2 each, to remove "Afghans", "Sudanese" and "Eritrean" from
text about those countries. A country the pack does not carry must still be
caught, in the noun or the adjective, so the check asks this table which
country a word names and then asks the pack whether it has that country.

One word can name two countries ("Congolese", "Guinean"): it is supported when
the pack has either.
"""

from __future__ import annotations

import functools
import re

from interpreter import names

#: Adjectives and people, singular and plural. A form ending in "+" also
#: stands with an "s". Every country in horizon_scanner/hs_country_list.txt
#: must be here (interpreter/tests/test_demonyms.py), and so are the states a
#: report is likely to name beside them.
FORMS: dict[str, str] = {
    "AFG": "Afghan+, Afghani+", "DZA": "Algerian+", "AGO": "Angolan+",
    "ARM": "Armenian+", "AZE": "Azerbaijani+, Azeri+", "BGD": "Bangladeshi+",
    "BLR": "Belarusian+, Belarussian+", "BEN": "Beninese, Beninois", "BOL": "Bolivian+",
    "BIH": "Bosnian+, Herzegovinian+", "BWA": "Botswanan+, Motswana, Batswana",
    "BRA": "Brazilian+", "BFA": "Burkinabe+, Burkinabé+, Burkinan+", "BDI": "Burundian+, Burundese",
    "KHM": "Cambodian+", "CMR": "Cameroonian+", "CPV": "Cape Verdean+, Cabo Verdean+",
    "CAF": "Central African+", "TCD": "Chadian+", "CHL": "Chilean+", "CHN": "Chinese",
    "COL": "Colombian+", "COM": "Comorian+, Comoran+", "COG": "Congolese",
    "CRI": "Costa Rican+", "CIV": "Ivorian+, Ivoirian+", "HRV": "Croatian+, Croat+",
    "CUB": "Cuban+", "CYP": "Cypriot+", "COD": "Congolese", "DJI": "Djiboutian+",
    "DOM": "Dominican+", "ECU": "Ecuadorian+, Ecuadorean+", "EGY": "Egyptian+",
    "SLV": "Salvadoran+, Salvadorean+, Salvadorian+",
    "GNQ": "Equatorial Guinean+, Equatoguinean+, Guinean+", "ERI": "Eritrean+",
    "SWZ": "Swazi+, Emaswati, Liswati", "ETH": "Ethiopian+", "FJI": "Fijian+",
    "GAB": "Gabonese", "GMB": "Gambian+", "GEO": "Georgian+", "GHA": "Ghanaian+",
    "GTM": "Guatemalan+", "GIN": "Guinean+", "GNB": "Bissau-Guinean+, Guinean+",
    "GUY": "Guyanese", "HTI": "Haitian+", "HND": "Honduran+", "IND": "Indian+",
    "IDN": "Indonesian+", "IRN": "Iranian+", "IRQ": "Iraqi+", "ISR": "Israeli+",
    "JOR": "Jordanian+", "KAZ": "Kazakhstani+, Kazakh+", "KEN": "Kenyan+",
    "KGZ": "Kyrgyzstani+, Kyrgyz", "LAO": "Laotian+, Lao", "LBN": "Lebanese",
    "LSO": "Basotho, Mosotho, Sotho", "LBR": "Liberian+", "LBY": "Libyan+",
    "MDG": "Malagasy, Madagascan+", "MWI": "Malawian+", "MYS": "Malaysian+",
    "MDV": "Maldivian+", "MLI": "Malian+", "MRT": "Mauritanian+", "MEX": "Mexican+",
    "MDA": "Moldovan+", "MNG": "Mongolian+", "MAR": "Moroccan+", "MOZ": "Mozambican+",
    "MMR": "Burmese, Myanmarese, Myanma", "NAM": "Namibian+",
    "NPL": "Nepali+, Nepalese", "NIC": "Nicaraguan+", "NER": "Nigerien+, Nigérien+",
    "NGA": "Nigerian+", "PRK": "North Korean+, Korean+", "PAK": "Pakistani+",
    "PSE": "Palestinian+, Gazan+", "PAN": "Panamanian+",
    "PNG": "Papua New Guinean+, Papuan+", "PER": "Peruvian+",
    "PHL": "Filipino+, Filipina+, Philippine", "POL": "Polish, Pole+",
    "RUS": "Russian+", "RWA": "Rwandan+, Rwandese", "SEN": "Senegalese",
    "SRB": "Serbian+, Serb+", "SLE": "Sierra Leonean+", "SLB": "Solomon Islander+",
    "SOM": "Somali+, Somalian+, Somalilander+", "ZAF": "South African+",
    "KOR": "South Korean+, Korean+", "SSD": "South Sudanese", "LKA": "Sri Lankan+",
    "SDN": "Sudanese", "SUR": "Surinamese", "SYR": "Syrian+", "TWN": "Taiwanese",
    "TJK": "Tajikistani+, Tajik+", "TZA": "Tanzanian+, Zanzibari+", "THA": "Thai+",
    "TLS": "Timorese, East Timorese", "TGO": "Togolese", "TUN": "Tunisian+",
    "TUR": "Turkish, Turk+", "TKM": "Turkmen+", "UGA": "Ugandan+", "UKR": "Ukrainian+",
    "UZB": "Uzbekistani+, Uzbek+", "VEN": "Venezuelan+", "VNM": "Vietnamese",
    "YEM": "Yemeni+, Yemenite+", "ZMB": "Zambian+", "ZWE": "Zimbabwean+",
    # Not scanned, but named beside countries that are.
    "ALB": "Albanian+", "ARG": "Argentine+, Argentinian+", "AUS": "Australian+",
    "AUT": "Austrian+", "BHS": "Bahamian+", "BHR": "Bahraini+", "BRB": "Barbadian+",
    "BEL": "Belgian+", "BLZ": "Belizean+", "BTN": "Bhutanese", "BRN": "Bruneian+",
    "BGR": "Bulgarian+", "CAN": "Canadian+", "CZE": "Czech+", "DNK": "Danish, Dane+",
    "DMA": "Dominican+", "EST": "Estonian+", "FIN": "Finnish, Finn+", "FRA": "French, Frenchmen",
    "DEU": "German+", "GBR": "British, Briton+", "GRC": "Greek+", "GRD": "Grenadian+",
    "HUN": "Hungarian+", "ISL": "Icelandic, Icelander+", "IRL": "Irish", "ITA": "Italian+",
    "JAM": "Jamaican+", "JPN": "Japanese", "KIR": "I-Kiribati", "RKS": "Kosovar+, Kosovan+",
    "KWT": "Kuwaiti+", "LVA": "Latvian+", "LTU": "Lithuanian+", "MKD": "Macedonian+",
    "MLT": "Maltese", "MUS": "Mauritian+", "FSM": "Micronesian+", "MNE": "Montenegrin+",
    "NLD": "Dutch", "NZL": "New Zealander+", "NOR": "Norwegian+", "OMN": "Omani+",
    "PRY": "Paraguayan+", "PRT": "Portuguese", "PRI": "Puerto Rican+", "QAT": "Qatari+",
    "ROU": "Romanian+", "WSM": "Samoan+", "SAU": "Saudi Arabian+, Saudi+",
    "SYC": "Seychellois", "SGP": "Singaporean+", "SVK": "Slovak+, Slovakian+",
    "SVN": "Slovenian+, Slovene+", "ESP": "Spanish, Spaniard+", "SWE": "Swedish, Swede+",
    "CHE": "Swiss", "TON": "Tongan+", "TTO": "Trinidadian+", "TUV": "Tuvaluan+",
    "ARE": "Emirati+", "USA": "American+", "URY": "Uruguayan+", "VUT": "Vanuatuan+, Ni-Vanuatu",
    "ESH": "Sahrawi+",
}

#: Other names the same country goes by, beside the country table's own.
ALIASES: dict[str, str] = {
    "AFG": "Islamic Emirate of Afghanistan", "BIH": "Bosnia and Herzegovina, Bosnia, Herzegovina",
    "CPV": "Cabo Verde", "CAF": "CAR", "CIV": "Côte d'Ivoire, Ivory Coast",
    "COD": "Democratic Republic of the Congo, DR Congo, DRC, Congo-Kinshasa",
    "COG": "Republic of the Congo, Republic of Congo, Congo-Brazzaville, Congo",
    "CZE": "Czechia", "GBR": "United Kingdom, Britain, UK", "GIN": "Guinea",
    "IRN": "Islamic Republic of Iran", "KOR": "South Korea, Republic of Korea",
    "LAO": "Lao PDR", "MKD": "North Macedonia", "MMR": "Burma", "NLD": "Holland",
    "PRK": "DPRK", "PSE": "Palestinian Territory, Palestinian Territories, Gaza, Gaza Strip, West Bank",
    "RUS": "Russian Federation", "SVK": "Slovakia", "SWZ": "Swaziland", "SYR": "Syrian Arab Republic",
    "TLS": "East Timor", "TUR": "Türkiye, Turkiye", "TZA": "Zanzibar",
    "ARE": "UAE, Emirates", "USA": "United States of America, US, USA, America",
    "VNM": "Viet Nam", "KGZ": "Kyrgyz Republic", "COM": "Comoro Islands",
}

#: Places whose name borrows a country's. They say nothing about whether the
#: pack has that country.
REGIONS = (
    "Indian Ocean", "Lake Chad Basin", "Lake Chad", "Gulf of Guinea", "Mozambique Channel",
    "South China Sea", "East China Sea", "Philippine Sea", "Niger River", "Niger Delta",
    "Niger Basin", "Jordan River", "Jordan Valley", "Indian Dipole", "Indian summer monsoon",
    "Latin America", "Latin American", "Latin Americans", "Central America", "Central American",
    "Central Americans", "South America", "South American", "South Americans", "North America",
    "North American", "North Americans", "American Red Cross", "Gulf of Mexico", "Congo Basin",
    "Congo River", "Sea of Japan", "Malay Peninsula", "Turkish Straits",
)

#: Names in the country table that are ordinary words or too rare to matter.
_TABLE_SKIP = {"ANT", "CHI", "UMI", "ATA", "HMD", "IOT", "ATF"}


def _expand(text: str) -> list[str]:
    out: list[str] = []
    for form in text.split(","):
        form = form.strip()
        if form.endswith("+"):
            out += [form[:-1], form[:-1] + "s"]
        elif form:
            out.append(form)
    return out


@functools.lru_cache(maxsize=1)
def _table() -> dict[str, frozenset[str]]:
    """{name or adjective, lower case: the ISO3 codes it can mean}."""
    out: dict[str, set[str]] = {}
    for iso3, name in names._country_map().items():
        if iso3 in _TABLE_SKIP:
            continue
        for form in (re.sub(r"\s*\(.*\)", "", name), names.country_name(iso3)):
            if "(" not in form:
                out.setdefault(form.lower(), set()).add(iso3)
    for table in (FORMS, ALIASES):
        for iso3, text in table.items():
            for form in _expand(text):
                out.setdefault(form.lower(), set()).add(iso3)
    return {k: frozenset(v) for k, v in out.items()}


def _pattern(phrases) -> str:
    # Longest first, so "South Sudanese" is never read as "Sudanese".
    parts = [
        re.escape(p).replace(r"\ ", r"[\s-]+").replace("'", "['’]")
        for p in sorted(phrases, key=len, reverse=True)
    ]
    return r"(?<![\w-])(?:" + "|".join(parts) + r")(?!\w)"


@functools.lru_cache(maxsize=1)
def _finder() -> re.Pattern:
    return re.compile(_pattern([*_table(), *(r.lower() for r in REGIONS)]))


#: A question id names its country: "eri_ace_fatalities_2026-11".
_QUESTION_ID = re.compile(r"\b([a-z]{3})_(?:ace|dr|fl|tc|hw|di|cu|pa|eq)_[a-z0-9]")


def _key(text: str) -> str:
    return re.sub(r"[\s]+", " ", text.lower().replace("’", "'"))


def _codes(matched: str) -> frozenset[str]:
    key, table = _key(matched), _table()
    return table.get(key) or table.get(key.replace("-", " ")) or frozenset()


def mentions(text: str) -> list[tuple[int, int, str, frozenset[str]]]:
    """(start, end, words, ISO3 codes) for each capitalised country mention.

    A region that borrows a country's name is returned with no codes, so the
    caller can step over it.
    """
    regions = {r.lower() for r in REGIONS}
    out = []
    lowered = text.lower()
    if len(lowered) != len(text):  # a letter whose lower case is longer
        lowered = "".join(c.lower() if len(c.lower()) == 1 else c for c in text)
    for m in _finder().finditer(lowered):
        words = text[m.start():m.end()]
        if not words[:1].isupper():
            continue
        # "us" and "car" are words; "US" and "CAR" are countries.
        if m.group(0) in _ACRONYMS and not words.isupper():
            continue
        codes = frozenset() if _key(m.group(0)) in regions else _codes(m.group(0))
        out.append((m.start(), m.end(), words, codes))
    return out


_ACRONYMS = {"us", "usa", "uk", "uae", "car", "drc", "dprk"}


@functools.lru_cache(maxsize=4)
def countries_in(evidence_lower: str) -> frozenset[str]:
    """The countries a lower-case pack text carries: named, adjectival, or as
    the first part of a question id."""
    out: set[str] = {m.group(1).upper() for m in _QUESTION_ID.finditer(evidence_lower)}
    regions = {r.lower() for r in REGIONS}
    seen = {m.group(0) for m in _finder().finditer(evidence_lower)}
    for words in seen:
        if words in _ACRONYMS or _key(words) in regions:
            continue  # lower case has lost the difference between US and us
        out |= _codes(words)
    return frozenset(out)
