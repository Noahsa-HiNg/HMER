from posformer_v2.metrics import ExpRateMeter, braces_balanced, edit_distance


def test_edit_distance():
    assert edit_distance([], []) == 0
    assert edit_distance("a b c".split(), "a b c".split()) == 0
    assert edit_distance("a b c".split(), "a x c".split()) == 1
    assert edit_distance("a b".split(), "a b c d".split()) == 2
    assert edit_distance("x".split(), []) == 1


def test_meter():
    m = ExpRateMeter()
    m.update("1", "a + b".split(), "a + b".split())
    m.update("2", "a - b".split(), "a + b".split())
    m.update("3", "{ a".split(), "a".split())
    s = m.summary()
    assert s["n"] == 3 and abs(s["exprate"] - 100 / 3) < 1e-9
    assert abs(s["le1"] - 100.0) < 1e-9
    assert abs(s["unbalanced_braces"] - 100 / 3) < 1e-9
    assert braces_balanced("{ { } }".split()) and not braces_balanced("} {".split())
