"""Tests for Z3 'name' field renaming in datatype encoding.

Z3's DatatypeSortRef reserves .name() to return the sort's name, so
data model fields named 'name' are renamed to '_{TypeName}_name' in
the Z3 encoding.  These tests verify that:
  - to_z3_datatype renames the field correctly
  - to_z3 / from_z3 round-trip preserves the Python 'name' field
  - proj(expr, 'name') finds the renamed accessor
  - The expression parser's dot-access (x.name) resolves correctly
  - _value_derived_from finds values nested in 'name' fields
"""

import z3
import pytest
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Test data models with a 'name' field
# ---------------------------------------------------------------------------

class ProductItem(BaseModel):
    name: str = Field(description="Product name")
    item_id: str = Field(description="Item identifier")
    price: float = Field(description="Price")


class SimpleNamed(BaseModel):
    name: str
    value: int


class NoNameField(BaseModel):
    label: str
    value: int


# ===========================================================================
# to_z3_datatype: field renaming
# ===========================================================================

class TestDatatypeFieldRenaming:
    def test_name_field_is_renamed(self):
        from soteria.utils.data_model_transformer import to_z3_datatype
        sort = to_z3_datatype(SimpleNamed, {})
        # The Z3 sort should have an accessor named '_SimpleNamed_name', not 'name'
        ctor = sort.constructor(0)
        accessor_names = [sort.accessor(0, i).name() for i in range(ctor.arity())]
        assert "_SimpleNamed_name" in accessor_names
        assert "name" not in accessor_names
        # 'value' should be unchanged
        assert "value" in accessor_names

    def test_no_rename_when_no_name_field(self):
        from soteria.utils.data_model_transformer import to_z3_datatype
        sort = to_z3_datatype(NoNameField, {})
        ctor = sort.constructor(0)
        accessor_names = [sort.accessor(0, i).name() for i in range(ctor.arity())]
        assert "label" in accessor_names
        assert "value" in accessor_names

    def test_product_item_name_renamed(self):
        from soteria.utils.data_model_transformer import to_z3_datatype
        sort = to_z3_datatype(ProductItem, {})
        ctor = sort.constructor(0)
        accessor_names = [sort.accessor(0, i).name() for i in range(ctor.arity())]
        assert "_ProductItem_name" in accessor_names
        assert "item_id" in accessor_names
        assert "price" in accessor_names


# ===========================================================================
# to_z3 / from_z3 round-trip
# ===========================================================================

class TestNameFieldRoundtrip:
    def test_to_z3_simple_named(self):
        from soteria.utils.data_model_transformer import to_z3_datatype
        from soteria.utils.z3_eval import to_z3, from_z3

        sort = to_z3_datatype(SimpleNamed, {})
        obj = SimpleNamed(name="hello", value=42)
        z3_expr = to_z3(obj, sort)
        assert z3_expr is not None

        # Round-trip back
        result = from_z3(z3_expr, {SimpleNamed.__name__: SimpleNamed})
        assert isinstance(result, SimpleNamed)
        assert result.name == "hello"
        assert result.value == 42

    def test_to_z3_product_item(self):
        from soteria.utils.data_model_transformer import to_z3_datatype
        from soteria.utils.z3_eval import to_z3, from_z3

        sort = to_z3_datatype(ProductItem, {})
        obj = ProductItem(name="Widget", item_id="abc123", price=9.99)
        z3_expr = to_z3(obj, sort)

        result = from_z3(z3_expr, {ProductItem.__name__: ProductItem})
        assert isinstance(result, ProductItem)
        assert result.name == "Widget"
        assert result.item_id == "abc123"
        assert result.price == 9.99


# ===========================================================================
# proj() accessor
# ===========================================================================

class TestProjNameField:
    def test_proj_name_field(self):
        from soteria.utils.data_model_transformer import to_z3_datatype
        from soteria.utils.z3_eval import to_z3
        from soteria.verify import proj

        sort = to_z3_datatype(SimpleNamed, {})
        obj = SimpleNamed(name="test", value=7)
        z3_expr = to_z3(obj, sort)

        # proj(expr, "name") should find the renamed accessor transparently
        name_val = proj(z3_expr, "name")
        assert name_val is not None
        assert z3.simplify(name_val) == z3.StringVal("test")

    def test_proj_non_name_field(self):
        from soteria.utils.data_model_transformer import to_z3_datatype
        from soteria.utils.z3_eval import to_z3
        from soteria.verify import proj

        sort = to_z3_datatype(SimpleNamed, {})
        obj = SimpleNamed(name="test", value=7)
        z3_expr = to_z3(obj, sort)

        val = proj(z3_expr, "value")
        assert z3.simplify(val) == z3.IntVal(7)

    def test_proj_missing_field_raises(self):
        from soteria.utils.data_model_transformer import to_z3_datatype
        from soteria.utils.z3_eval import to_z3
        from soteria.verify import proj

        sort = to_z3_datatype(SimpleNamed, {})
        obj = SimpleNamed(name="test", value=7)
        z3_expr = to_z3(obj, sort)

        with pytest.raises(ValueError, match="not found"):
            proj(z3_expr, "nonexistent")


# ===========================================================================
# Expression parser dot-access
# ===========================================================================

class TestExprParserNameField:
    def test_dot_access_name_field(self):
        from soteria.utils.data_model_transformer import to_z3_datatype
        from soteria.utils.expr_parser import parse_expr

        sort = to_z3_datatype(SimpleNamed, {})

        # parse_expr takes (expr, ctx_sorts, type_ctx)
        result = parse_expr("x.name", {"x": sort}, {})
        assert result.sort() == z3.StringSort()

    def test_dot_access_regular_field(self):
        from soteria.utils.data_model_transformer import to_z3_datatype
        from soteria.utils.expr_parser import parse_expr

        sort = to_z3_datatype(SimpleNamed, {})

        result = parse_expr("x.value", {"x": sort}, {})
        assert result.sort() == z3.IntSort()

    def test_dot_access_name_in_comparison(self):
        from soteria.utils.data_model_transformer import to_z3_datatype
        from soteria.utils.z3_eval import to_z3
        from soteria.utils.expr_parser import parse_expr

        sort = to_z3_datatype(SimpleNamed, {})
        obj = SimpleNamed(name="target", value=10)
        x_concrete = to_z3(obj, sort)

        # Parse with sort context, then substitute concrete value
        x = z3.Const("x", sort)
        expr = parse_expr("x.name == 'target'", {"x": sort}, {})
        check = z3.simplify(z3.substitute(expr, (x, x_concrete)))
        assert check == z3.BoolVal(True)


# ===========================================================================
# _value_derived_from with 'name' field
# ===========================================================================

class TestValueDerivedFromNameField:
    def test_derived_from_name_field(self):
        from soteria.verify.trace import _value_derived_from

        obj = ProductItem(name="Widget", item_id="abc123", price=9.99)
        assert _value_derived_from(obj, "Widget") is True
        assert _value_derived_from(obj, "abc123") is True
        assert _value_derived_from(obj, "nonexistent") is False

    def test_derived_from_nested_name_field(self):
        """Value nested in an object with a 'name' field inside a list."""
        from soteria.verify.trace import _value_derived_from

        class Order(BaseModel):
            items: list = []

        item = ProductItem(name="Widget", item_id="abc123", price=9.99)
        order = Order(items=[item])
        assert _value_derived_from(order, "Widget") is True
        assert _value_derived_from(order, "abc123") is True
