from datetime import timedelta

from groundtruth.config import COMPONENTS, NEGATIVE_MARGIN_DAYS
from groundtruth.data.cases import build_cases


def test_splits_are_disjoint_by_machine(cases):
    dev = {c.machine_id for c in cases if c.split == "dev"}
    test = {c.machine_id for c in cases if c.split == "test"}
    assert dev and test and not (dev & test)


def test_build_is_deterministic(con, cases):
    assert build_cases(con) == cases


def test_failure_labels_match_failures_table(con, cases):
    for c in (c for c in cases if c.kind == "failure"):
        truth = sorted(r[0] for r in con.execute(
            "SELECT failure FROM failures WHERE machineID = ? AND datetime = ?",
            [c.machine_id, c.as_of]).fetchall())
        assert list(c.label) == truth
        assert set(c.label) <= set(COMPONENTS)


def test_normal_cases_are_far_from_failures(con, cases):
    margin = timedelta(days=NEGATIVE_MARGIN_DAYS)
    for c in (c for c in cases if c.kind == "normal"):
        assert c.label == ()
        near = con.execute(
            "SELECT count(*) FROM failures WHERE machineID = ? AND datetime BETWEEN ? AND ?",
            [c.machine_id, c.as_of - margin, c.as_of + margin]).fetchone()[0]
        assert near == 0, c.case_id
