import numpy as np
import pytest
from src.Validator import Validator

@pytest.fixture
def validator() -> Validator:
    return Validator()

@pytest.mark.parametrize("value", [1, 10, np.int32(3), np.int64(7)])
def test_validate_positive_integer_accepts_positive_integers(validator: Validator, value: int | np.integer) -> None:
    validator.validate_positive_integer(value, "field")

@pytest.mark.parametrize("value", [0, -1, 2.0, "1", None, np.float64(1.0)])
def test_validate_positive_integer_rejects_invalid_values(validator: Validator, value: object) -> None:
    with pytest.raises(ValueError, match="field"):
        validator.validate_positive_integer(value, "field")

@pytest.mark.parametrize("value", [1, 0.5, np.int64(2), np.float32(1.5)])
def test_validate_positive_number_accepts_positive_numbers(validator: Validator, value: int | float | np.number) -> None:
    validator.validate_positive_number(value, "field")

@pytest.mark.parametrize("value", [0, -0.5, "1", None])
def test_validate_positive_number_rejects_invalid_values(validator: Validator, value: object) -> None:
    with pytest.raises(ValueError, match="field"):
        validator.validate_positive_number(value, "field")

@pytest.mark.parametrize("value", [0, 0.5, np.int64(2), np.float32(1.5)])
def test_validate_non_negative_number_accepts_non_negative_numbers(validator: Validator, value: int | float | np.number) -> None:
    validator.validate_non_negative_number(value, "field")

@pytest.mark.parametrize("value", [-1, -0.5, "1", None])
def test_validate_non_negative_number_rejects_invalid_values(validator: Validator, value: object) -> None:
    with pytest.raises(ValueError, match="field"):
        validator.validate_non_negative_number(value, "field")

@pytest.mark.parametrize("value", [0, 1, 0.5, np.float64(0.3), np.int64(1)])
def test_validate_percentage_accepts_values_between_0_and_1(validator: Validator, value: int | float | np.number) -> None:
    validator.validate_percentage(value, "field")

@pytest.mark.parametrize("value", [-0.1, 1.1, "0.5", None])
def test_validate_percentage_rejects_invalid_values(validator: Validator, value: object) -> None:
    with pytest.raises(ValueError, match="field"):
        validator.validate_percentage(value, "field")

def test_validate_sum_less_than_or_equal_accepts_sum_within_limit(validator: Validator) -> None:
    validator.validate_sum_less_than_or_equal(0.4, 0.6, "a", "b", 1.0)

def test_validate_sum_less_than_or_equal_rejects_sum_above_limit(validator: Validator) -> None:
    with pytest.raises(ValueError, match="a and b"):
        validator.validate_sum_less_than_or_equal(0.6, 0.5, "a", "b", 1.0)

@pytest.mark.parametrize("value", [10, 11, 10.5])
def test_validate_greater_than_or_equal_accepts_values_from_minimum(validator: Validator, value: float | int) -> None:
    validator.validate_greater_than_or_equal(value, 10, "a", "b")

def test_validate_greater_than_or_equal_rejects_values_below_minimum(validator: Validator) -> None:
    with pytest.raises(ValueError, match=r"a must be greater than or equal to b \(10\)"):
        validator.validate_greater_than_or_equal(9, 10, "a", "b")

def test_validate_at_least_one_defined_accepts_one_defined_field(validator: Validator) -> None:
    validator.validate_at_least_one_defined({"a": None, "b": 0})

def test_validate_at_least_one_defined_rejects_all_none(validator: Validator) -> None:
    with pytest.raises(ValueError, match="a, b"):
        validator.validate_at_least_one_defined({"a": None, "b": None})
