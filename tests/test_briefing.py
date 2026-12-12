from harness.briefing import INSTRUCTIONS, SCRATCH, STRATEGY, WEB, kernel_tools, machine, packages


def test_the_briefing_names_the_pinned_packages():
    assert "torch==" in packages("flux3_klein")
    assert packages("fake") == "not listed"
    assert "{packages}" in INSTRUCTIONS and "{web}" in INSTRUCTIONS and "{web}" in STRATEGY and "{hosts}" in WEB


def test_the_briefing_says_what_this_machine_has_of_the_gpu_box():
    on_modal = machine({"target": "flux3_klein", "host": "modal-cpu"})
    assert "`/usr/local/lib/python3.12/site-packages`" in on_modal and "`nvcc`" in on_modal
    assert "does not have the packages" in machine({"target": "flux3_klein", "host": "laptop"})


def test_on_the_gpu_machine_the_briefing_names_its_gpu_python_and_keeps_the_gpus_for_scratch(monkeypatch, tmp_path):
    monkeypatch.setattr("harness.briefing.gpu_python", lambda target: tmp_path / "env" / "bin" / "python")
    said = machine({"target": "flux3_klein", "host": "laptop"}).replace("\n  ", " ")
    assert f"`{tmp_path / 'env' / 'bin' / 'python'}` imports" in said and "python3.12/site-packages" in said
    assert "with `scratch`" in said
    assert machine({"target": "fake", "host": "modal-cpu"}) == ""  # the fake target has no GPU box


def test_the_briefing_puts_the_profile_before_the_knowledge_base():
    assert INSTRUCTIONS.index("Start from the profile") < INSTRUCTIONS.index("Then use `.harness/bin/kb`")


def test_the_message_of_the_campaign_is_in_the_briefing():
    from harness.briefing import briefing
    from harness.compare import Limits

    state = {"target": "fake", "gpu": "cpu", "sessions": 0, "streak": 0, "gpu_dollars": 0.0,
             "quick_repeats": 3, "timed_passes": 3,
             "caps": {"max_failures_in_a_row": 3, "gpu_dollars": 1.0, "hours": 1.0}}
    assert "From the person" not in briefing(state, [], "", Limits(1.0, 2.0))
    page = briefing(state | {"message": "Try a CUDA graph first."}, [], "", Limits(1.0, 2.0))
    assert "Try a CUDA graph first." in page and page.index("# Rules") < page.index("Try a CUDA graph first.")


def test_the_briefing_explains_the_profile_of_a_test():
    assert "under the profiler" in INSTRUCTIONS and "profile <test id>" in INSTRUCTIONS


def test_the_briefing_lets_a_test_hold_several_changes_and_name_each():
    assert "A test may hold several changes" in INSTRUCTIONS and "Make one change" not in INSTRUCTIONS
    assert "The hypothesis names each change of the test." in INSTRUCTIONS


def test_the_briefing_says_what_a_scratch_run_has():
    from harness.briefing import briefing
    from harness.compare import Limits
    from harness.gpu import bench, held

    state = {"target": "fake", "gpu": "L40S", "sessions": 0, "streak": 0, "gpu_dollars": 0.0,
             "quick_repeats": 3, "timed_passes": 3,
             "caps": {"max_failures_in_a_row": 3, "gpu_dollars": 1.0, "hours": 1.0}}
    page = briefing(state, [], "", Limits(1.0, 2.0))
    assert "`.harness/bin/scratch <script.py> [arguments]`" in page and "# Scratch runs" in page
    assert "on one L40S GPU" in page and "A script has 900 s" in page and "any number of runs" in page
    assert "`$BEST_CODE`, the folder `../best`" in page and "`$PRACTICE_STORE`" in page
    assert ".harness/scratch/<run>.stdout" in page and "lasts for the whole campaign" in page
    assert "The source of the installed packages" in page and "bit for bit" not in page
    for name in ("load", "cases", "warm", "output", "check", "original", "state", "limits"):  # the names are real
        assert f"bench.{name}(" in page and callable(getattr(bench, name))
    assert "--cold" not in page and "warm session" not in page
    warm = briefing(state, [], "", Limits(1.0, 2.0), warm=True)
    assert "`.harness/bin/scratch scratch/<name>.py [arguments]` runs the script in the warm session" in warm
    assert "`.harness/bin/scratch --cold scratch/<name>.py [arguments]`" in warm and callable(bench.keep)
    assert "`bench.keep(name, make, *code)`" in warm and all(name in held.LOADERS for name in
                                                             ("safetensors.torch", "torch", "transformers.modeling_utils",
                                                              "diffusers.models.modeling_utils"))


def test_the_briefing_explains_rule_b_only_with_step_limits():
    from harness.adapter import Target
    from harness.briefing import correctness
    from harness.compare import Limits, StepLimits

    plain = correctness(Limits(0.01, 0.5), Target())
    assert "at most 0.01" in plain and "Rule B" not in plain and "always fails" not in plain
    steps = StepLimits(error=0.007, bias=0.55, backstop_mean=0.08, backstop_worst=2.0)
    page = correctness(Limits(0.01, 0.5, steps), Target())
    assert "Rule A: the image is the same as its original" in page and "at most 0.007" in page
    assert "same math in another order passes" in page and "`start`, `step` and `decode`" in page
    assert "same sampler code as `generate`" in page and "{" not in page


def test_the_briefing_says_that_nobody_answers_and_invites_a_project():
    from harness.briefing import ALONE, briefing, strategy_briefing
    from harness.compare import Limits

    state = {"id": "c", "target": "fake", "gpu": "cpu", "sessions": 0, "streak": 0, "gpu_dollars": 0.0,
             "quick_repeats": 3, "timed_passes": 3,
             "caps": {"max_failures_in_a_row": 3, "gpu_dollars": 1.0, "hours": 1.0}}
    page = briefing(state, [], "", Limits(1.0, 2.0), session_s=70 * 60)  # the session's time, as the campaign has it
    assert page.index(ALONE) < page.index("# One session") < page.index("a step of a project")
    assert page.index("Opening it is your\nown decision") < page.index("The rules:\n")
    assert "This session ends after at most 70 minutes" in page and "When a test has given a verdict" not in page
    strategy = strategy_briefing(state, [], "", Limits(1.0, 2.0), session_s=20 * 60)
    assert "No person reads this session" in strategy and "This session ends after at most 20 minutes" in strategy


def test_the_briefing_names_the_kernel_tools():
    assert "nvidia-cutlass-dsl" in packages("flux3_klein") and "flash-attn-4" in packages("flux3_klein")
    said = " ".join(kernel_tools("flux3_klein").split())
    assert "`flash-attn-4`" in said and "kb show kernels/tools.md" in said and "Blackwell" not in said
    assert kernel_tools("fake") == "" and "{tools}" in SCRATCH  # a target without kernel tools gets no such rule


def test_the_briefing_says_that_a_test_times_more_while_its_gain_is_undecided():
    from harness.briefing import briefing
    from harness.compare import Limits

    state = {"target": "fake", "gpu": "cpu", "sessions": 0, "streak": 0, "gpu_dollars": 0.0,
             "quick_repeats": 3, "timed_passes": 3,
             "caps": {"max_failures_in_a_row": 3, "gpu_dollars": 1.0, "hours": 1.0}}
    page = " ".join(briefing(state, [], "", Limits(1.0, 2.0)).split())
    assert "While the gain is neither enough nor out of reach" in page and "z grows with each look (2.74, 3.08)" in page
    assert "against the same best as earlier tests of this campaign pools their runs with its own" in page
    page = " ".join(briefing(state | {"quick_repeats": 2, "timed_passes": 1}, [], "", Limits(1.0, 2.0)).split())
    assert "you name, 2 times" in page and "A test looks at the gain after 1 runs of every kind" in page


def test_the_briefing_names_the_count_of_the_gpus_and_the_card_of_their_type():
    from harness.briefing import briefing
    from harness.compare import Limits

    state = {"target": "fake", "gpu": "B200:8", "sessions": 0, "streak": 0, "gpu_dollars": 0.0,
             "quick_repeats": 3, "timed_passes": 3,
             "caps": {"max_failures_in_a_row": 3, "gpu_dollars": 1.0, "hours": 1.0}}
    page = briefing(state, [], "", Limits(1.0, 2.0))
    assert "faster on 8 B200 GPUs," in page and "runs one Python script on 8 B200 GPUs," in page
    assert "# The B200 GPU\n" in page and "No page for" not in page
    assert "faster on one B200 GPU," in briefing(state | {"gpu": "B200"}, [], "", Limits(1.0, 2.0))


def test_the_table_of_kinds_counts_the_words_of_a_prompt_only_when_a_prompt_has_text():
    from harness.briefing import kinds

    assert "words in the practice prompt" in kinds("fake") and "\n3     64x128" in kinds("fake")
    table = kinds("ergo")  # its cases hold their workload in params, and their prompts are empty
    assert "words" not in table and table.splitlines()[-1].split()[:2] == ["7", "32x512x16"]


def test_the_briefing_shows_the_share_of_each_kind_of_the_workload():
    from harness.briefing import kinds
    from harness import report

    table = kinds("fake", "batched")
    assert "'batched'" in table and "batch" in table and "60.0%" in table and "10.0%" in table
    assert table.count("33.3%") == 0 and kinds("fake").count("33.3%") == 3
    assert "workload batched" in report.head({"id": "c", "workload": "batched", "stopped": "", "saved": "now",
                                              "sessions": 0, "seconds": 0, "gpu_dollars": 0, "agent_dollars": 0})[0]


def test_the_briefing_says_whether_gpu_runs_take_turns():
    from harness.briefing import briefing
    from harness.compare import Limits

    state = {"target": "fake", "gpu": "H100", "sessions": 0, "streak": 0, "gpu_dollars": 0.0,
             "quick_repeats": 3, "timed_passes": 3,
             "caps": {"max_failures_in_a_row": 3, "gpu_dollars": 1.0, "hours": 1.0}}
    own = " ".join(briefing(state, [], "", Limits(1.0, 2.0)).split())
    assert "also while another one runs, and each GPU run has one H100 GPU of its own." in own
    one = " ".join(briefing(state, [], "", Limits(1.0, 2.0), shared=True).split())
    assert "GPU of its own" not in one
    assert ("This machine has one H100 GPU, and one GPU run at a time uses it: a test, a checkpoint or a script that "
            "starts while another GPU run is in progress waits until that run ends, and that run is not disturbed. The "
            "command's output says so at once, with what the GPU runs and about how long it has left.") in one
    eight = " ".join(briefing(state | {"gpu": "B200:8"}, [], "", Limits(1.0, 2.0), shared=True).split())
    assert "This machine has 8 B200 GPUs, and one GPU run at a time uses them all:" in eight
