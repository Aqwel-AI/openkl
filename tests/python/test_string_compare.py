import openkl as okl


def test_string_series_comparison_uses_native_path_with_nulls():
    left = okl.Series(["paid", None, "open", "paid"], name="left")
    right = okl.Series(["paid", "", "paid", None], name="right")

    # Preserve the established get_string() representation of null entries.
    assert (left == right).to_list() == [True, False, False, False]
    assert (left != right).to_list() == [False, True, True, True]


def test_categorical_series_comparison():
    left = okl.Categorical(["a", "b", "a"], name="left")
    right = okl.Categorical(["a", "a", "b"], name="right")

    assert (left == right).to_list() == [True, False, False]
    assert (left != right).to_list() == [False, True, True]
