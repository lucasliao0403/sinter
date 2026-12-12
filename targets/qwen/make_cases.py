"""Writes the cases of Qwen 3.8 27B: one practice case for each kind of workload to cases/practice.json, and one
hidden case for each to the store. See `targets/shared/make_cases.py` for the commands and what a kind is.

  python -m targets.qwen.make_cases [again | table] [--new-practice]
"""

from targets.shared import make_cases

TARGET = "qwen"

KINDS = [
    ("1", 1, 512, 64, "One short request with a long answer: each decode step reads all 51 GB of weights."),
    ("2", 1, 4096, 32, "One request with a mid-size context."),
    ("3", 1, 32768, 16, "One long context: the 16 attention layers attend to 32,768 tokens, while the 48 linear "
                        "layers keep a state of fixed size."),
    ("4", 8, 2048, 32, "Eight mid-size requests."),
    ("5", 8, 4096, 16, "Eight long requests: a prefill of 32,768 tokens in 8 rows."),
    ("6", 32, 1024, 32, "A batch of 32 requests with mid-size prompts."),
    ("7", 64, 256, 32, "The largest decode batch: the float32 states of the linear layers of 64 requests, 9.7 GB, "
                       "are read and written at each step."),
]


if __name__ == "__main__":
    make_cases.main(TARGET, KINDS)
