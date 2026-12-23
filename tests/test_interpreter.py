import pytest

from project.interpreter import exec_program


@pytest.mark.parametrize(
    "bounds, expected",
    [
        ("[0]", {0}),
        ("[2]", {2}),
        ("[1..2]", {1, 2}),
        ("[1..]", {1, 2, 3}),
    ],
)
def test_repetition(bounds, expected):
    program = f"""
        let g is graph
        add edge (0, "a", 1) to g
        add edge (1, "a", 2) to g
        add edge (2, "a", 3) to g
        let r = for v in [0] return u where u reachable from v in g by "a" ^ {bounds}
    """

    assert exec_program(program) == {"r": expected}


def test_intersection_requires_the_same_word():
    program = """
        let g is graph
        add edge (0, "a", 1) to g
        add edge (1, "b", 2) to g
        add edge (0, "c", 2) to g
        let p = "a" . p . "b" | "a" ^ [0]
        let x = return u,v where u reachable from v in g by p & "c"
        let y = return u,v where u reachable from v in g by ("a" . "b") & p
        let z = return u,v where u reachable from v in g by ("a" . "b") & "c"
    """

    assert exec_program(program) == {"x": set(), "y": {(0, 2)}, "z": set()}


def test_pattern_keeps_its_original_binding():
    program = """
        let g is graph
        add edge (0, "a", 1) to g
        add edge (1, "b", 2) to g
        let p = "a" . q
        let q = "b"
        let q = "c"
        let r = return u where u reachable from v in g by p
    """

    assert exec_program(program) == {"r": {2}}


def test_query_result_as_set_element():
    program = """
        let g is graph
        add edge (0, "a", 1) to g
        let r = return u where u reachable from v in g by "a"
        let nested = [r, [2]]
    """

    assert exec_program(program) == {"r": {1}}
