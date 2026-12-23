import pytest

from project.parser import program_to_tree
from project.type_inference import (
    PAIR_SET,
    VERTEX_SET,
    Type,
    TypeInferenceError,
    infer_types,
    typing_program,
)


def _parse(program):
    tree, valid = program_to_tree(program)
    assert valid
    return tree


def test_rebinding_uses_previous_value():
    tree = _parse("""
        let p = "a"
        let label = p
        let p = p . "b"
        let edge1 = (0, label, 1)
    """)

    assert infer_types(tree) == {"p": Type.FA, "label": Type.CHAR, "edge1": Type.EDGE}


def test_recursive_and_regular_patterns():
    tree = _parse("""
        let p = "a" . q | "b"
        let q = p . "c"
        let r = "a" ^ [1..3]
        let s = (p & r) ^ [0..]
    """)

    assert infer_types(tree) == {
        "p": Type.RSM,
        "q": Type.RSM,
        "r": Type.FA,
        "s": Type.RSM,
    }


def test_query_variables_are_local():
    tree = _parse("""
        let g is graph
        let u = "a"
        let vertices1 = return u where u reachable from v in g by "b"
        let pairs = return v,u where u reachable from v in g by "c"
        let label = u
    """)

    assert infer_types(tree) == {
        "g": Type.GRAPH,
        "u": Type.CHAR,
        "vertices1": VERTEX_SET,
        "pairs": PAIR_SET,
        "label": Type.CHAR,
    }


@pytest.mark.parametrize(
    "program",
    [
        "let x = missing",
        "let x = y let y = 1",
        'let xs = [1, "a"]',
        'let p = "a" ^ [3..1]',
        "let g = 1 add vertex 2 to g",
        'let g is graph add vertex "a" to g',
        "let g is graph let r = return u where u reachable from v in g by 1",
        'let g is graph let r = return u where u reachable from v in g by "a" let x = v',
    ],
)
def test_type_error(program):
    tree = _parse(program)

    with pytest.raises(TypeInferenceError):
        infer_types(tree)
    assert not typing_program(program)


def test_type_error_points_to_edge_label():
    tree = _parse("let g is graph\nadd edge (0, 42, 1) to g")

    with pytest.raises(TypeInferenceError, match="Expected char, got int") as error:
        infer_types(tree)

    assert (error.value.line, error.value.column) == (2, 14)


def test_typing_program_rejects_syntax_error():
    assert not typing_program("let x =")


def test_typing_program_accepts_forward_pattern_reference():
    assert typing_program('let p = "a" . q let q = "b" | "c"')


@pytest.mark.parametrize("bounds", ["[0]", "[3]", "[3..]", "[3..5]"])
def test_repetition_preserves_pattern_type(bounds):
    tree = _parse(f'let p = "a" . p . "b" | "c" let q = p ^ {bounds}')

    assert infer_types(tree)["q"] == Type.RSM
