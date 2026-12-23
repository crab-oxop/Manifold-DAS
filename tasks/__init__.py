from .cyclic import clock, months
from .linebreaking import linebreaking
from .number_compare import number_compare
from .year_offset import year_offset

LLM_TASKS = {"cyclic_months": months, "cyclic_clock": clock, "linebreaking": linebreaking,
             "number_compare": number_compare, "year_offset": year_offset}
