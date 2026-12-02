from presentation.format import eur, mio, num, pct, short_name


def test_short_name_ohne_rechtsform():
    assert short_name("Deutsche Telekom AG") == "Deutsche Telekom"
    assert short_name("Mercedes-Benz Group AG") == "Mercedes-Benz"
    assert short_name("Fresenius SE & Co. KGaA") == "Fresenius"
    assert short_name("Arrow Electronics, Inc.") == "Arrow Electronics"
    assert short_name("Repsol, S.A.") == "Repsol"
    assert short_name("Vodafone Group Plc") == "Vodafone"
    assert short_name("Shell plc") == "Shell"
    assert short_name("SEB Bank SE") == "SEB Bank"                       # „SE“ nur als Endung, nicht in „SEB“
    assert short_name("Cash (EUR)") == "Cash (EUR)"
    assert short_name("LVMH Moët Hennessy Louis Vuitton SE") == "LVMH Moët Hennessy Louis …"


def test_german_formats():
    assert num(1234567.891, 2) == "1.234.567,89"
    assert num(-0.5, 1, signed=True) == "-0,5"
    assert num(3, 0, signed=True) == "+3"
    assert num(float("nan")) == num(None) == "–"
    assert pct(0.1234) == "12,3 %"
    assert pct(-0.25, 0, signed=True) == "-25 %"
    assert eur(1500) == "1.500 €"
    assert mio(9_999) == "9.999 Mio."
    assert mio(162_393.9) == "162,4 Mrd."
