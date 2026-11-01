class Validator:
    def validate_positive_integer(self, value: int, field_name: str) -> bool:
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"Value for field {field_name} must be a positive integer.")

        return True

    def validate_percentage(self, value: float|int, field_name: str) -> bool:
        if not isinstance(value, (int, float)) or not (0 <= value <= 1):
            raise ValueError(f"Value for field {field_name} must be a float between 0 and 1.")

        return True

    def validate_sum_less_than_or_equal(self, value1: float|int, value2: float|int, field_name1: str, field_name2: str, sum_value: float|int) -> bool:
        if not isinstance(value1, (int, float)):
            raise ValueError(f"Value for field {field_name1} must be numeric.")

        if not isinstance(value2, (int, float)):
            raise ValueError(f"Value for field {field_name2} must be numeric.")

        if value1 + value2 > sum_value:
            raise ValueError(f"The sum of {field_name1} and {field_name2} must be less than or equal to {sum_value}.")

        return True
