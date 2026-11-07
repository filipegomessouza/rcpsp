import numpy as np

INTEGER_TYPES = (int, np.integer)
NUMBER_TYPES = (int, float, np.integer, np.floating)

class Validator:
    def validate_positive_integer(self, value: int, field_name: str) -> None:
        if not isinstance(value, INTEGER_TYPES) or value <= 0:
            raise ValueError(f"Value for field {field_name} must be a positive integer.")

    def validate_positive_number(self, value: float|int, field_name: str) -> None:
        if not isinstance(value, NUMBER_TYPES) or value <= 0:
            raise ValueError(f"Value for field {field_name} must be a positive number.")

    def validate_non_negative_number(self, value: float|int, field_name: str) -> None:
        if not isinstance(value, NUMBER_TYPES) or value < 0:
            raise ValueError(f"Value for field {field_name} must be a non-negative number.")

    def validate_percentage(self, value: float|int, field_name: str) -> None:
        if not isinstance(value, NUMBER_TYPES) or not (0 <= value <= 1):
            raise ValueError(f"Value for field {field_name} must be a number between 0 and 1.")

    def validate_sum_less_than_or_equal(self, value1: float|int, value2: float|int, field_name1: str, field_name2: str, sum_value: float|int) -> None:
        if value1 + value2 > sum_value:
            raise ValueError(f"The sum of {field_name1} and {field_name2} must be less than or equal to {sum_value}.")

    def validate_greater_than_or_equal(self, value: float|int, minimum: float|int, field_name: str, minimum_field_name: str) -> None:
        if value < minimum:
            raise ValueError(f"Value for field {field_name} must be greater than or equal to {minimum_field_name} ({minimum}).")

    def validate_at_least_one_defined(self, fields: dict[str, object]) -> None:
        if all(value is None for value in fields.values()):
            raise ValueError(f"At least one of the fields {', '.join(fields)} must be defined.")
