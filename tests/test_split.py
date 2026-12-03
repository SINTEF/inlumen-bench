import re

from inlumen_bench import split


def test_the_split_covers_every_case_once():
    dev, test = split.cases("dev"), split.cases("test")
    assert len(dev) == 26 and len(test) == 74
    assert not set(dev) & set(test)
    assert sorted(dev + test) == [f"{n:03d}" for n in range(1, 101)]


def test_cases_already_inspected_are_dev_and_transportation_is_test():
    assert {f"{n:03d}" for n in range(1, 20)} <= set(split.cases("dev"))
    assert split.of("061_transportation_x") == "test" and split.of("016") == "dev"
    assert split.of("999") == ""


def test_variants_of_a_task_stay_on_one_side():
    # 024, 025 (_v2) and 026 (_v3) are one task group drawn into dev; 031-035 one group in test.
    assert {split.of(c) for c in ("024", "025", "026")} == {"dev"}
    assert {split.of(c) for c in ("031", "032", "033", "034", "035")} == {"test"}
    assert re.search(r"_vN variants", split.load()["rule"])
