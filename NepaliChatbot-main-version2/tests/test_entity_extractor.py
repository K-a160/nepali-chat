from backend.services.entity_extractor import extract_entities, extract_query_entities, normalize


def test_suffixes_are_handled():
    assert extract_entities("सगरमाथा सोलुखुम्बु जिल्लामा पर्छ।") == ["सगरमाथा", "सोलुखुम्बु"]
    assert "काठमाडौं" in extract_entities("काठमाडौंको जनसंख्या")


def test_no_match_inside_longer_words():
    # भोजपुर (district) must not match inside भोजपुरी (language)
    assert extract_entities("भोजपुरी भाषा") == ["भोजपुरी"]
    # इन्द्र must not match inside इन्द्रजात्रा
    assert "इन्द्र" not in extract_entities("इन्द्रजात्रा काठमाडौंमा मनाइन्छ")


def test_longest_match_wins():
    ents = extract_entities("कोशी प्रदेशको राजधानी विराटनगर हो")
    assert "कोशी प्रदेश" in ents and "कोशी" not in ents


def test_spelling_variants_and_english_aliases():
    assert normalize("काठमाडौँ") == normalize("काठमाडौं")
    assert extract_query_entities("Where is Mount Everest?") == ["सगरमाथा"]
    assert "काठमाडौं" in extract_query_entities("population of Kathmandu")


def test_pattern_rule_finds_unknown_names_but_not_noise():
    ents = extract_entities("झिल्मिल ताल सुन्दर छ। यी नदी हिमालबाट आउँछन्।")
    assert "झिल्मिल ताल" in ents
    assert "यी नदी" not in ents
