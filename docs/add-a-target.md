# Add a target

A target is one model, in the folder `targets/<name>/`. The harness finds every folder of `targets/` with an `adapter.py` (`names` in `harness/adapter.py`). Nothing in `harness/` is specific to one model.

## Files

`targets/fake` is the smallest example: a tiny model that runs on a CPU.

- `code/`: the starting code. A campaign edits a copy of this folder, and this folder makes the original outputs, so do not edit it. For `fake` it is `fakemodel.py`.
- `adapter.py`: a class `Target` that loads the code and makes the output of a case (see below).
- `agent_notes.md`: notes on this model, which every briefing shows, such as the entry points that the agent must keep.
- `cases/practice.json`: one practice prompt for each kind of input.
- `workloads/<name>.json` (optional): a workload, its kinds with the share of each (see `harness/workload.py`). Its cases are in `cases/<name>/`. Without `workloads/default.json`, the default workload is the kinds of `cases/practice.json`, each with the same share.
- the hidden cases: in the store, at `targets/<name>/kinds/hidden.json`. A target whose hidden cases are no secret, such as a fake one, keeps them in the repository, in `cases/hidden.json`, which serves when the store has none.
- `calibration/`: the candidates that set the allowed difference: `candidates.json` lists them with their group, and `<name>.patch` is each one's change to the starting code (see `harness/calibration.py`).
- `limits.json`: the allowed difference for each GPU type (`cpu` for `fake`), and the step limits when the target has single steps. `sinter calibrate --write` writes it.

A target that runs on a GPU adds:

- `runtime.json`: the GPU, the pinned packages, the weight files of a run and the kernel tools (`kernel_tools`: compilers and packages that the image installs after the pinned packages, without changing any of their versions; see `knowledge/kernels/tools.md`).
- `make_cases.py`: puts the hidden cases in the store, one of each kind of `cases/practice.json`, which it keeps; it draws the practice cases only when the file is missing or with `--new-practice` (`targets/shared/command.py`). `targets/shared/make_cases.py` does it for a language model. A `make_cases.py` that passes `workloads=True` takes `--workload <name>` and draws the kinds of that workload.
- `README.md`: the source of the code, the licenses of the code and the weights, and the table of the kinds.

## What a target provides

An adapter (`harness/adapter.py`) loads the code and makes the output of a case with `generate`. The output is any numpy array: an image for FLUX 3 Image Klein, the scores of the new tokens for a language model. An image case with `batch` above 1 asks for that many images of its prompt, with seeds `seed`, `seed + 1`, ..., in one call; the adapter stacks them (`seeds` and `stacked` in `harness/adapter.py`), each is compared with its own original, and the time is that of the call. The adapter also says:

- `difference`: how far an output is from its original, as the two numbers that the limits bound, `mean` and `worst`. The default compares images: the mean difference and the worst 16 x 16 spot, on the 0 to 255 scale.
- `output_file`: the file of an output for a person to look at. The default is a PNG image.
- `output`, `kind` and `limits_text`: the words of the target in the text that the agent reads. The defaults are those of an image model.
- `floor`: the smallest limits that calibration sets, on the scale of `difference`.
- the single steps, if it has them: for a language model a step can be a layer, and a state the hidden states between two layers. See [Single steps](how-it-works.md#single-steps).

An image model on a GPU subclasses `ImageModel` of `targets/shared/image.py`, which times the stages that the adapter watches, makes a batch in one call when the code can and reads the peak memory. `targets/flux3_klein` and `targets/ming_image_02_design` use it.

For a language model, `targets/shared/llm.py` is the adapter of a model served as an engine serves it: a model's adapter names only its start code, its weights, its tokens and its memory budget. `targets/qwen` and `targets/ergo` use it.

## Make it ready

A target on a GPU needs its hidden cases in the store (`python -m targets.<name>.make_cases`, once for each store), its weights (`sinter weights`), its originals on each GPU type (`sinter originals`) and its limits there (`sinter calibrate --write`) before a test can judge a change. The `limits.json` of each real target in the repository holds the limits on the B200; for another GPU type, run `originals` and then `calibrate --write` with that `--gpu`. See [Commands](commands.md).
