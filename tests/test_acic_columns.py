"""The ACIC file names columns x_1 through x_58. That is not a clinical dictionary."""

from care_trace.acic import arm_b_is_defined, deidentified_names


def test_deidentified_acic_columns_do_not_define_arm_b():
    names = deidentified_names()
    assert len(names) == 58
    assert names[0] == "x_1"
    assert names[-1] == "x_58"
    assert arm_b_is_defined(names) is False


def test_named_columns_would_allow_an_arm_split():
    assert arm_b_is_defined(["age", "birth_weight"]) is True
