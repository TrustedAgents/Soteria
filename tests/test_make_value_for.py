"""Tests for make_value_for function in z3_eval.py."""

import pytest
from typing import Dict, List

from soteria.utils.z3_eval import make_value_for


class TestMakeValueForPrimitives:
    """Test primitive type conversions."""

    def test_int(self):
        assert make_value_for(42, int) == 42

    def test_float(self):
        assert make_value_for(3.14, float) == 3.14

    def test_bool(self):
        assert make_value_for(True, bool) is True

    def test_str_with_quotes(self):
        """DSL-style quoted strings should have quotes stripped."""
        assert make_value_for("'hello'", str) == "hello"

    def test_str_without_quotes(self):
        """Plain strings should pass through unchanged."""
        assert make_value_for("hello", str) == "hello"


class TestMakeValueForList:
    """Test list type conversions."""

    def test_plain_list(self):
        """Plain list type should pass through values."""
        result = make_value_for([1, 2, 3], list)
        assert result == [1, 2, 3]

    def test_typed_list_int(self):
        """List[int] should convert elements to int."""
        result = make_value_for([1, 2, 3], List[int])
        assert result == [1, 2, 3]

    def test_typed_list_str(self):
        """List[str] should handle string elements."""
        result = make_value_for(["a", "b"], List[str])
        assert result == ["a", "b"]

    def test_typed_list_str_with_quotes(self):
        """List[str] should strip DSL-style quotes."""
        result = make_value_for(["'a'", "'b'"], List[str])
        assert result == ["a", "b"]

    def test_nested_list(self):
        """List[List[int]] should handle nested lists."""
        result = make_value_for([[1, 2], [3, 4]], List[List[int]])
        assert result == [[1, 2], [3, 4]]


class TestMakeValueForDict:
    """Test dict type conversions."""

    def test_plain_dict(self):
        """Plain dict type should pass through values."""
        result = make_value_for({"a": 1, "b": 2}, dict)
        assert result == {"a": 1, "b": 2}

    def test_dict_with_list_values(self):
        """Plain dict with list values should work."""
        result = make_value_for(
            {"Header1": ["Value1"], "Header2": ["Value2"]},
            dict
        )
        assert result == {"Header1": ["Value1"], "Header2": ["Value2"]}

    def test_typed_dict(self):
        """Dict[str, int] should convert values."""
        result = make_value_for({"a": 1, "b": 2}, Dict[str, int])
        assert result == {"a": 1, "b": 2}

    def test_typed_dict_with_list_values(self):
        """Dict[str, List[int]] should handle nested types."""
        result = make_value_for(
            {"nums": [1, 2, 3], "more": [4, 5]},
            Dict[str, List[int]]
        )
        assert result == {"nums": [1, 2, 3], "more": [4, 5]}
