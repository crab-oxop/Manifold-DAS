import pytest

from manifold_das import ValueSplit, contiguous_split, hole_and_tail_split
from tasks.base import TaskSpec, assert_aligned

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SPLITS = {
    "months": (contiguous_split(MONTHS, 7), 7, 5),
    "mod113": (contiguous_split(range(113), 68), 68, 45),
    "counts": (hole_and_tail_split(range(10, 66), (25, 35), 56), 35, 21),
}


@pytest.mark.parametrize("name", SPLITS)
def test_no_value_leaks(name):
    split, n_train, n_test = SPLITS[name]
    assert set(split.train).isdisjoint(split.test)
    assert (len(split.train), len(split.test)) == (n_train, n_test)
    train, test = set(split.train), set(split.test)
    assert all(b in train and s in train for b, s in split.pairs("in_dist"))
    assert all(b in train and s in test for b, s in split.pairs("ood_source"))
    assert all(b in test and s in test for b, s in split.pairs("ood_both"))


def test_spec_values_are_held_out():
    assert SPLITS["mod113"][0].test == tuple(range(68, 113))
    assert SPLITS["counts"][0].test == (*range(25, 36), *range(56, 66))


def test_overlap_and_bad_holes_are_rejected():
    with pytest.raises(ValueError, match="both train and test"):
        ValueSplit((1, 2), (2, 3))
    with pytest.raises(ValueError, match="hole"):
        hole_and_tail_split(range(10, 66), (10, 20), 56)


def digit_encode(text):
    """Toy tokenizer that, like Qwen2.5's, makes every digit its own token."""
    tokens, word = [], ""
    for ch in text:
        if ch.isdigit() or ch == " ":
            tokens += [word] if word else []
            word = "" if ch.isdigit() else " "
            tokens += [ch] if ch.isdigit() else []
        else:
            word += ch
    return tokens + ([word] if word else [])


def number_task(values):
    return TaskSpec("number", contiguous_split(values, len(values) // 2),
                    prompt=lambda v: f"Is {v} large?", prefix=lambda v: f"Is {v}")


def test_fixed_width_numbers_align_on_the_final_digit():
    position = assert_aligned(digit_encode, number_task(range(10, 100)))
    assert digit_encode("Is 47 large?")[position] == "7"


def test_mixed_width_numbers_are_rejected():
    with pytest.raises(ValueError, match="disagree"):
        assert_aligned(digit_encode, number_task(range(5, 15)))
