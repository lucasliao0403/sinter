"""Puts one hidden case for each kind of input in the store. The practice cases in cases/practice.json are kept; it
draws them too when the file is missing or with --new-practice. See `targets/shared/command.py`.

  python -m targets.flux3_klein.make_cases [--workload <name>] [--new-practice] [--modal] [--yes]
      the cases of a workload. The target's GPU Python counts the tokens, or with --modal a paid Modal CPU
      sandbox, which asks first, unless given --yes.
  python -m targets.flux3_klein.make_cases table
      the table of the kinds, for README.md

The kinds are those of a workload, in `workloads/<name>.json`. A kind is one image size with one text length, and as
many images per call as its ``batch``, 1 when it has none. The text length is the number of tokens after the text
encoder has padded the prompt to a multiple of 80. So each prompt is fitted with the model's own tokenizer.

The cases are drawn at random, and the hidden ones are never printed. So no person and no agent has seen them.
The prompts do not need to be good. They need to differ in what a lossy change damages: lettering, faces, fine
texture and flat color.
"""

import json
import secrets

from harness.cases import GROUPS, Case
from harness.workload import DEFAULT, definition
from targets.shared import command

PAD = 80  # the text encoder pads the tokens of a prompt to a multiple of this


# Counts the tokens of each prompt as flux3.text_encoder.TextEncoder.encode does, before it pads them.
COUNT_TOKENS = """
import json, sys
from transformers import AutoProcessor
processor = AutoProcessor.from_pretrained(sys.argv[1])
def count(prompt):
    text = processor.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True)
    return len(processor.tokenizer(text)["input_ids"])
print(json.dumps([count(prompt) for prompt in json.load(open(sys.argv[2]))]))
"""

WORDS = ["OPEN", "LATE", "FRESH", "NORTH", "QUIET", "HARBOR", "SALT", "EMBER", "ORCHARD", "TIDE", "PAPER", "LUCKY"]
SURFACES = ["a hand-painted shop sign", "a neon sign in a window", "a letterpress poster", "a chalkboard menu",
            "an enamel street sign", "a stamped metal plate", "a cereal box", "a paperback book cover"]
PEOPLE = ["an old fisherman", "a young woman with freckles", "a man with a grey beard", "a girl with braided hair",
          "a woman in her sixties with silver hair", "a boy with a gap in his teeth", "a welder with a lifted mask",
          "a violinist with closed eyes"]
MATERIALS = ["knitted wool", "wet moss on bark", "cracked dry clay", "woven rattan", "frost on a window",
             "rusted iron with flaking paint", "a peacock feather", "raw silk", "coarse sea salt", "brushed aluminium"]
OBJECTS = ["a teapot", "a bicycle", "a lighthouse", "a cactus in a pot", "a pair of scissors", "a sailboat",
           "a desk lamp", "a rocket", "an umbrella", "a fox"]
COLORS = ["mustard yellow", "teal", "coral", "pale pink", "navy blue", "mint green", "cream", "brick red"]
LIGHT = ["in soft window light", "at golden hour", "under an overcast sky", "lit by one bare bulb",
         "in hard noon sun", "in blue evening light"]
PLACES = ["on a brick wall", "in a rainy street at night", "on a wooden table", "in a quiet workshop",
          "against a white tiled wall", "in a market stall"]
EXTRA = ["The depth of field is shallow and the background falls away into soft blur.",
         "Small scratches, dust and fingerprints are visible on every surface.",
         "The colors are muted, with deep shadows and a slight film grain.",
         "The composition is centered and symmetrical, with wide margins on every side.",
         "Fine threads, pores and tiny hairs are sharp and clearly resolved.",
         "A second, smaller light source adds a thin warm rim on one edge."]
MORE = ["The surface under the subject is worn, with faint rings and a few shallow dents.",
        "A thin haze softens everything that is far from the lens.",
        "The palette stays within two neighbouring hues and one accent.",
        "Every edge of the subject is crisp, and no part of it is cut off by the frame.",
        "Reflections show the shape of a window that is out of view.",
        "The shadows are long and fall toward the lower left corner.",
        "Tiny specks float in the air and catch the light.",
        "The background is a single plain tone with a slow gradient from top to bottom.",
        "There is no text, no watermark and no border anywhere in the picture.",
        "The image is finished and detailed, as a careful photographer or illustrator would deliver it.",
        "A faint vignette darkens the four corners.",
        "The highlights are soft and never clip to pure white.",
        "Nothing in the scene moves, and nothing is blurred by motion.",
        "The camera is level with the subject and looks straight at it.",
        "A few drops of water sit on the nearest surface.",
        "The texture of the paper or the wall behind shows through in places."]


def prompt(kind: int, pick) -> str:
    if kind == 0:
        return f'{pick(SURFACES)} with the words "{pick(WORDS)} {pick(WORDS)}" in bold letters, {pick(PLACES)}'
    if kind == 1:
        return f"a close portrait photo of {pick(PEOPLE)}, {pick(LIGHT)}, 85mm lens"
    if kind == 2:
        return f"a macro photo of {pick(MATERIALS)}, {pick(LIGHT)}"
    return f"a flat vector illustration of {pick(OBJECTS)} on a plain {pick(COLORS)} background, three colors"


def versions(subject: int, tokens: int) -> list[str]:
    """One prompt at growing lengths: the base, then the base with one more sentence each time."""
    sentences = []
    while len(sentences) < tokens // 8:  # a sentence has more than 8 tokens, so the last version is long enough
        sentences += secrets.SystemRandom().sample(EXTRA + MORE, len(EXTRA + MORE))
    base = prompt(subject, secrets.choice)
    return [base] + [base + ". " + " ".join(sentences[:count]) for count in range(1, tokens // 8 + 1)]


def draw(count_tokens, groups=GROUPS, workload: str = DEFAULT, avoid: frozenset[str] = frozenset()) -> list[Case]:
    """A case of each kind of ``workload`` in each of ``groups``, with no hidden prompt among ``avoid``.
    ``count_tokens`` gives the token count of each prompt."""
    kinds = definition("flux3_klein", workload)["kinds"]
    drawn = [(group, kind, versions((index + (group == "hidden")) % 4, kind["text_tokens"]))
             for index, kind in enumerate(kinds) for group in groups]
    counts = iter(count_tokens([text for _, _, texts in drawn for text in texts]))
    fits = [(group, [text for text in texts if -(-next(counts) // PAD) * PAD == kind["text_tokens"]])
            for group, kind, texts in drawn]
    cases = []
    for (group, kind, _), prompt in zip(drawn, command.choose(fits, avoid)):
        if prompt is None:
            raise SystemExit(f"No new prompt of kind {kind['kind']} has {kind['text_tokens']} tokens. Run it again.")
        cases.append(Case(f"{group[0]}{int(kind['kind']):02d}", prompt, secrets.randbelow(2**32), group,
                          kind["kind"], {name: kind[name] for name in ("width", "height", "batch") if name in kind}))
    return cases


def count_tokens(prompts: list[str], modal: bool) -> list[int]:
    from harness.runners import LocalRunner, ModalRunner

    runner = ModalRunner("flux3_klein", "") if modal else LocalRunner("", "flux3_klein")
    out = runner.python(COUNT_TOKENS, {"prompts.json": json.dumps(prompts)},
                        "{weights}/flux-3-image-klein/text_encoder", "{job}/prompts.json")
    return json.loads(out.strip().splitlines()[-1])


def table(workload: str = DEFAULT) -> str:
    lines = ["| Kind | Size | Image tokens | Text tokens | Why |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {k['kind']} | {k['width']}×{k['height']} | {k['width'] // 16 * (k['height'] // 16)} | "
              f"{k['text_tokens']} | {k['why']} |" for k in definition("flux3_klein", workload)["kinds"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    def drawn(groups, *, workload, modal, avoid):
        return draw(lambda prompts: count_tokens(prompts, modal), groups, workload, avoid)

    command.main("flux3_klein", drawn, table, argv, modal="a sandbox counts the tokens of the prompts",
                 workloads=True)


if __name__ == "__main__":
    main()
