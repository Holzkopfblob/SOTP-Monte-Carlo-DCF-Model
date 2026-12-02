from application.research_kit import parallel


def _quadrat(x: int) -> int:
    if x == 3:
        raise ValueError("drei")
    return x * x


def test_parallel_liefert_alle_und_faengt_fehler():
    res = dict(parallel(_quadrat, [1, 2, 3, 4], workers=2))
    assert {k: v for k, v in res.items() if k != 3} == {1: 1, 2: 4, 4: 16}
    assert isinstance(res[3], ValueError)
