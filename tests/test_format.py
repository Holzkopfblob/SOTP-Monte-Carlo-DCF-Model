from presentation.format import eur, num, pct, short_name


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


