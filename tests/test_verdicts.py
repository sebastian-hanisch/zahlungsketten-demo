"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier."""

import zkt_evaluation as ev


def test_shock_verdict_branches():
    kind, text = ev.verdict_shock(0, 4, 40)
    assert kind == "success" and "Kein Ausfall" in text and "4 geschockten" in text
    kind, text = ev.verdict_shock(4, 4, 40)                                           # genau die geschockten Firmen
    assert kind == "info" and "4 von 40" in text and "nicht weiter" in text
    kind, text = ev.verdict_shock(10, 1, 40)
    assert kind == "info" and "**10** von 40" in text and "25,0 %" in text and "10,0-Fache" in text
    kind, text = ev.verdict_shock(40, 4, 40)
    assert kind == "warning" and "**40** von 40" in text and "100,0 %" in text and "10,0-Fache" in text


def test_shock_verdict_sees_unshocked_defaults_when_the_count_stays_small():
    # Zufallsnetz, Seed 0, s = 0,6: drei Ausfälle bei vier geschockten Firmen, aber Firma 8 ist nicht geschockt
    a = ev.analyse(ev.Settings(kind="zufall", seed=0, s=0.6))
    n_other = int(a.failed.sum() - a.failed[a.hit].sum())
    assert (a.n_failed, len(a.hit), n_other) == (3, 4, 1)
    kind, text = ev.verdict_shock(a.n_failed, len(a.hit), 40, None, n_other=n_other)
    assert kind == "info" and "nicht weiter" not in text and "davon 1 nicht geschockt" in text and "läuft durch das Netz" in text


def test_sweep_verdict_reports_the_jump_only_beyond_the_shocked_firms():
    # n = 10, b = 0,3, k = 6: bei s = 0,4 fallen erst die 6 geschockten Firmen aus, alle erst ab s = 0,6
    text = ev.verdict_sweep_forms(ev.sweep_forms(10, 0.3, 6), 10, 6)[1]
    assert "bis s = 0,5 höchstens die 6 geschockten Firmen" in text and "ab s = 0,6 fallen **100,0 %**" in text


def test_shock_verdict_names_the_insolvency_costs():
    assert "Insolvenzkosten: eine ausfallende Firma zahlt 80,0 % ihrer Mittel" in ev.verdict_shock(5, 2, 20, 0.8)[1]
    assert "Insolvenzkosten" not in ev.verdict_shock(5, 2, 20)[1]


def test_threshold_verdict_both_branches():
    kind, text = ev.verdict_threshold(0.1, 40, 3, None, None, None)
    assert kind == "success" and "k = 3 ≤ b (n − 1) = 3,90" in text and "keine Kaskade" in text
    kind, text = ev.verdict_threshold(0.1, 40, 4, 1.0, 10.0, 100.0)
    assert kind == "warning" and "s* = b·n/k = 1,000" in text and "10,0 %" in text and "100,0 %" in text and "die 4 geschockten" in text


def test_cost_verdict_both_branches():
    kind, text = ev.verdict_cost(0.8, 1.0, 0.107, 25, 100)
    assert kind == "warning" and "α = 0,80" in text and "10,7 %" in text and "**100,0 %**" in text and "25 von 100" in text
    kind, text = ev.verdict_cost(0.8, 0.1, 0.1, 0, 100)
    assert kind == "info" and "ändern die Insolvenzkosten hier nichts" in text and "10,0 %" in text and "0 von 100" in text
    assert ev.verdict_cost(0.8, 0.1, 0.1 + 1e-13, 0, 100)[0] == "info"                # Rundungsrauschen zählt nicht als Anstieg


def _rows(values):
    return [{"s": round(0.1 * i, 1), "mean": v} for i, v in enumerate(values)]


def test_forms_verdict_with_a_jump():
    forms = {"vollstaendig": _rows([0.0, 10.0, 10.0, 100.0, 100.0]), "ring": _rows([0.0, 20.0, 60.0, 70.0, 71.7]),
             "zufall": _rows([0.0, 5.0, 20.0, 26.5, 27.0]), "kernrand": _rows([0.0, 8.7, 8.7, 9.1, 8.7])}
    kind, text = ev.verdict_sweep_forms(forms, 40, 4)
    assert kind == "info"
    for part in ("bis s = 0,2 höchstens die 4 geschockten Firmen", "(10,0 %)", "ab s = 0,3 fallen **100,0 %**", "Im Mittel verliert der Ring höchstens 71,7 %", "das Zufallsnetz 27,0 %", "Kern–Rand-Netz 9,1 %"):
        assert part in text, part


def test_forms_verdict_without_a_jump():
    forms = {"vollstaendig": _rows([0.0, 2.5, 2.5]), "ring": _rows([0.0, 25.0, 25.0]), "zufall": _rows([0.0, 5.0, 6.4]), "kernrand": _rows([0.0, 2.2, 2.2])}
    kind, text = ev.verdict_sweep_forms(forms, 40, 1)
    assert kind == "info" and "höchstens 2,5 %" in text and "keine Kaskade" in text and "Ring höchstens 25,0 %" in text
