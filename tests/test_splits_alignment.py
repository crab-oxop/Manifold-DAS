import pytest

from manifold_das import ValueSplit, contiguous_split, hole_and_tail_split
from tasks import LLM_TASKS
from tasks.base import TaskSpec, answer_token, intervention_position, value_token_count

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
    return TaskSpec("number", contiguous_split(values, len(values) // 2), tuple((v, None) for v in values),
                    prompt=lambda v, c: f"Is {v} large?", prefix=lambda v, c: f"Is {v}",
                    answer=lambda v, c: " Yes" if v > 50 else " No")


def test_fixed_width_numbers_align_on_the_final_digit():
    n = value_token_count(digit_encode, number_task(range(10, 100)))
    assert digit_encode("Is 47 large?")[n - 1] == "7"


def test_mixed_width_numbers_are_rejected():
    with pytest.raises(ValueError, match="disagree"):
        value_token_count(digit_encode, number_task(range(5, 15)))


def test_answer_token_must_start_a_new_token():
    assert answer_token(digit_encode, "Is 47 large?", " Yes") == " Yes"
    with pytest.raises(ValueError, match="new token"):
        answer_token(digit_encode, "Is 47 lar", "ge")


@pytest.mark.parametrize("name", LLM_TASKS)
def test_llm_task_prompts_and_answers(name):
    task = LLM_TASKS[name]()
    used = {v for v, _ in task.examples}
    assert used == set(task.split.train) | set(task.split.test)
    for v, c in task.examples:
        assert task.prompt(v, c).startswith(task.prefix(v, c))
        assert intervention_position(digit_encode, task.prompt(v, c), task.prefix(v, c)) >= 0


def test_answers_by_hand():
    t = {name: make() for name, make in LLM_TASKS.items()}
    assert t["cyclic_months"].answer("November", 3) == " February"
    assert t["cyclic_clock"].answer("ten", 4) == " two" and t["cyclic_clock"].answer("eight", 4) == " twelve"
    assert (t["number_compare"].answer(47, 46), t["number_compare"].answer(12, 90)) == (" Yes", " No")
    assert (t["year_offset"].answer(1912, 1987), t["year_offset"].answer(2003, 1931)) == (" Yes", " No")
    assert t["linebreaking"].answer(16, ("", 20, "old")) == " old"   # 16 + space + 3 = 20 fits
    assert t["linebreaking"].answer(17, ("", 20, "old")) == "\n"


def test_linebreaking_prompts_are_wrapped_correctly():
    task = LLM_TASKS["linebreaking"]()
    for count, (prompt, width, following) in task.examples:
        flat, wrapped = prompt.removeprefix("Text: ").split("\n\n")
        lines = wrapped.split("\n")[1:]
        assert len(lines[-1]) == count and max(map(len, lines)) <= width
        assert flat.startswith(" ".join(lines) + " " + following)
        for line, after in zip(lines, lines[1:]):  # greedy: the next line's first word did not fit
            assert after is lines[-1] or len(line) + 1 + len(after.split()[0]) > width
