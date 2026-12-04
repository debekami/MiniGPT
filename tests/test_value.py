import pytest

from minigpt.autograd.value import Value

def test_value_add_backward():
    a = Value(2.0)
    b = Value(3.0)

    c = a + b
    c.backward()

    assert c.data == pytest.approx(5.0)
    assert a.grad == pytest.approx(1.0)
    assert b.grad == pytest.approx(1.0)
    assert c.grad == pytest.approx(1.0)
    
def test_value_init():
    a = Value(2.0)
    
    assert a.data == pytest.approx(2.0)
    assert a.grad == pytest.approx(0.0)
    assert a.parents == ()
    assert a.op == ""
    
def test_value_mul_backward():
    a = Value(2.0)
    b = Value(3.0)
    
    c = a * b
    c.backward()
    
    assert c.data == pytest.approx(6.0)
    assert a.grad == pytest.approx(3.0)
    assert b.grad == pytest.approx(2.0)
    
def test_value_chain_rule():
    a = Value(2.0)
    b = Value(3.0)
    c = Value(4.0)
    
    d = (a * b) * c
    d.backward()
    
    assert d.data == pytest.approx(24.0)
    assert a.grad == pytest.approx(12.0)
    assert b.grad == pytest.approx(8.0)
    assert c.grad == pytest.approx(6.0)
    
def test_value_gradient_accumulation():
    a = Value(2.0)
    b = Value(3.0)
    
    c = a * b + a
    c.backward()
    
    assert c.data == pytest.approx(8.0)
    assert a.grad == pytest.approx(4.0)
    assert b.grad == pytest.approx(2.0)
    
def test_value_repeated_operand():
    x = Value(5.0)
    
    y = x * x
    y.backward()
    
    assert y.data == pytest.approx(25.0)
    assert x.grad == pytest.approx(10.0)