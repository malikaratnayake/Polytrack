from polytrack.validation.configpath import get_path, set_path


def test_get_path_nested_dict():
    d = {"a": {"b": {"c": 5}}}
    assert get_path(d, ["a", "b", "c"]) == 5


def test_get_path_missing_returns_none():
    d = {"a": {}}
    assert get_path(d, ["a", "b", "c"]) is None


def test_get_path_list_index():
    d = {"a": [1, 2, 3]}
    assert get_path(d, ["a", 1]) == 2


def test_get_path_list_index_out_of_range_returns_none():
    d = {"a": [1, 2]}
    assert get_path(d, ["a", 5]) is None


def test_set_path_creates_missing_dicts():
    d = {}
    set_path(d, ["a", "b", "c"], 42)
    assert d == {"a": {"b": {"c": 42}}}


def test_set_path_overwrites_existing_value():
    d = {"a": {"b": 1}}
    set_path(d, ["a", "b"], 2)
    assert d == {"a": {"b": 2}}


def test_set_path_extends_list():
    d = {"a": []}
    set_path(d, ["a", 2], "x")
    assert d == {"a": [None, None, "x"]}
