"""Puts one hidden case for each kind of input in the store. The practice cases in cases/practice.json are kept; it
draws them too when the file is missing or with --new-practice. See `targets/shared/command.py`.

  python -m targets.ming_image_02_design.make_cases [--new-practice] [--modal] [--yes]
      the cases. The target's GPU Python counts the tokens, or with --modal a paid Modal CPU
      sandbox, which asks first, unless given --yes.
  python -m targets.ming_image_02_design.make_cases table
      the table of the kinds, for README.md

A kind is one image size with one text length. The text length is the caption of the transformer: the 256 query
tokens and the tokens of the prompt in the chat template, padded to a multiple of 32. So each prompt is fitted with
the model's own processor.

The cases are drawn at random, and the hidden ones are never printed. So no person and no agent has seen them.
The prompts are design requests, as the model is used: pages, posters, slides, product visuals, transparent assets
and the structured JSON prompts that the maker recommends. They differ in what a lossy
change damages: small lettering, thin lines, flat color, gradients, photographic texture and the alpha channel.
"""

import json
import secrets

from harness.cases import GROUPS, Case
from targets.shared import command

TARGET = "ming_image_02_design"
QUERY = 256  # the learnable query tokens of the caption, before the tokens of the prompt
PAD = 32  # the transformer pads its caption to a multiple of this

# (kind, width, height, caption tokens, the styles its prompts are drawn from, why the kind is in the set)
KINDS = [
    ("1", 2048, 2048, 512, ("page", "product", "poster"), "The default size of the code and the model card, with a "
     "prompt as long as the card's example."),
    ("2", 1024, 1024, 512, ("page", "product", "poster"), "The size the card names for faster square images."),
    ("3", 2560, 1440, 512, ("page", "slide"), "The 16:9 example of the card: web pages and slides."),
    ("7", 1280, 720, 512, ("slide", "page"), "16:9 at the 1024 level, for slides. Its image tokens are padded to a multiple of 32."),
    ("8", 1920, 1080, 512, ("slide", "page"), "Full HD, a size between the levels: the code makes 1280×720 and scales the "
     "image up to the size asked for."),
    ("10", 2048, 2048, 320, ("asset",), "A short prompt for a transparent asset, with one of the maker's fixed phrases "
     "for an alpha channel."),
    ("12", 1024, 1024, 1664, ("layers",), "A structured JSON prompt, the form the maker recommends, as long as the "
     "maker's example. At 1024×1024 the caption is a large share of the tokens."),
]

# Counts the tokens of the prompt as the processor of infer.run_generation makes them, before the query tokens.
COUNT_TOKENS = """
import json, sys
from processing_bailingmm2 import load_bailingmm2_processor
processor = load_bailingmm2_processor(sys.argv[1])
def count(prompt):
    messages = [{"role": "HUMAN", "content": [{"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    return processor(text=[text], return_tensors="pt", image_gen_input_channels=4)["input_ids"].shape[1]
print(json.dumps([count(prompt) for prompt in json.load(open(sys.argv[2]))]))
"""

NAMES = ["Flow", "Northwind", "Kite", "Lumen", "Harbor", "Pebble", "Orbit", "Maple & Co", "Tidewater", "Quill",
         "Brightside", "Fernhill"]
WORDS = ["Plan your week", "Ship faster", "Made to last", "Fresh every morning", "Join the beta", "Spring sale",
         "Open late", "Read the report", "Book a demo", "Now in stock", "Learn more", "Free delivery"]
COLORS = ["deep purple", "teal", "coral", "mustard yellow", "navy blue", "forest green", "warm grey", "brick red",
          "sky blue", "black"]
PRODUCTS = ["a ceramic coffee mug", "a pair of running shoes", "a glass perfume bottle", "a leather backpack",
            "wireless earbuds in an open case", "a bottle of olive oil", "a mechanical wristwatch", "a desk lamp"]
OBJECTS = ["a paper airplane", "a potted cactus", "a vintage camera", "a slice of watermelon", "a golden trophy",
           "a stack of books", "a red umbrella", "a cartoon fox", "a rocket", "a hot air balloon"]
ALPHA = ["带透明通道，4通道RGBA图像", "透明背景，alpha通道，无底图", "抠图素材，背景alpha=0", "孤立主体，透明PNG图层",
         "不要白底，不要棋盘格，只要透明通道", "RGBA, 4-channel, transparent background",
         "isolated subject, alpha matte, no background", "cutout PNG, alpha=0 outside the object",
         "transparent canvas, not white, not checkerboard", "production RGBA layer for compositing"]
EXTRA = ["Modern sans-serif typography.", "Keep every heading and body line short and legible.",
         "Render all text exactly as written.", "Do not invent additional copy.", "Soft shadows under every card.",
         "Generous whitespace between the sections.", "Rounded corners of 12 pixels.", "Thin one-pixel dividers.",
         "Icons are simple line icons of one weight.", "The background is a subtle gradient from top to bottom.",
         "Small print at the bottom reads 'All rights reserved'.", "A grid of twelve columns aligns every block.",
         "The accent color is used only for buttons and links.", "Photographs have a warm, natural tone.",
         "Numbers use tabular figures.", "Labels are set in small caps.", "The layout is balanced and calm.",
         "Body text is dark grey on white.", "Headings are bold and tight.", "A thin border frames the whole canvas."]
OBJECT_EXTRA = ["Crisp clean edges all around.", "No shadow on the ground.", "Fine surface texture is visible.",
                "The subject is centered with a small margin.", "Soft highlights on the rounded parts.",
                "Bright saturated colors.", "A thin dark outline.", "Seen from a slight angle above.",
                "Glossy finish.", "Matte finish."]
LIGHT = ["soft daylight from the left", "warm studio light", "even flat light", "golden hour light through a window",
         "cool overcast light"]
STYLES = ["clean flat vector design", "photorealistic product photography", "modern editorial layout",
          "soft 3D illustration", "minimal Swiss-style graphic design"]


def describe(style: str, pick) -> str:
    """The base of a prompt in one style."""
    name, words, color = pick(NAMES), pick(WORDS), pick(COLORS)
    if style == "page":
        return (f"Landing page for a product called {name}. Top navigation with the wordmark '{name}' on the left and "
                f"links Product, Pricing, Docs on the right. A bold headline '{words}' and a {color} button "
                f"labeled '{pick(WORDS)}'. Below, three feature cards with small icons and one-line captions.")
    if style == "poster":
        return (f"Event poster for '{name} {pick(['Festival', 'Night', 'Summit', 'Market'])}'. A large headline "
                f"'{words}', the date '{secrets.randbelow(28) + 1} {pick(['May', 'June', 'October'])}', the venue in "
                f"small text, and a bold {color} abstract shape behind the title.")
    if style == "slide":
        return (f"Presentation slide titled '{words}' for {name}. Three bullet points with short phrases on the left, "
                f"a simple {color} bar chart with four labeled bars on the right, and a slide number in a corner.")
    if style == "product":
        return (f"E-commerce hero image of {pick(PRODUCTS)} on a {color} backdrop, {pick(LIGHT)}. The product name "
                f"'{name}' in large type and the price '${secrets.randbelow(90) + 9}.99' in a rounded badge.")
    if style == "asset":
        return f"{pick(ALPHA)}, {pick(OBJECTS)}, {pick(STYLES)}."
    raise ValueError(style)


def layer(index: int, pick) -> dict:
    """One layer of a structured prompt, back to front."""
    what = ["The background: a plain canvas with a soft gradient.", f"A panel in {pick(COLORS)} with rounded corners.",
            f"The main subject: {pick(PRODUCTS + OBJECTS)}, {pick(LIGHT)}.",
            f"A headline that reads \"{pick(WORDS)}\" in bold sans-serif.",
            f"A button labeled \"{pick(WORDS)}\" with a thin outline.", f"A logo wordmark \"{pick(NAMES)}\"."][index]
    size = [1.0, 0.8, 0.5, 0.6, 0.2, 0.15][index]
    return {"description": what,
            "coordinates": f"cx: 0.500, cy: {0.2 + 0.12 * index:.3f}, w: {size:.3f}, h: {size / 2:.3f}",
            "hierarchy_and_relation": "Behind every other layer." if index == 0 else f"In front of layer {index}.",
            "color_specs": [f"#{secrets.randbelow(2**24):06X}" for _ in range(2)]}


def structured(width: int, height: int, sentences: list[str], pick) -> str:
    """A structured prompt in the form of the maker's rewriter, with ``sentences`` spread over the layers."""
    layers = [layer(index, pick) for index in range(6)]
    for index, sentence in enumerate(sentences):
        layers[index % len(layers)]["description"] += " " + sentence
    canvas = {"aspect_ratio": f"{width} × {height} px", "ambient_lighting": pick(LIGHT),
              "image_style": pick(STYLES)}
    return json.dumps({"canvas_settings": canvas, "layers": layers}, indent=2, ensure_ascii=False)


def versions(style: str, width: int, height: int, tokens: int) -> list[str]:
    """One prompt at growing lengths: the base, then with one more sentence each time. A sentence has fewer tokens
    than ``PAD``, so some version has each padded length up to the longest."""
    sentences, pool = [], OBJECT_EXTRA if style == "asset" else EXTRA
    while len(sentences) < tokens // 6:  # a sentence has more than 6 tokens, so the last version is long enough
        sentences += secrets.SystemRandom().sample(pool, len(pool))
    if style == "layers":
        seed = secrets.randbits(64)
        pick = lambda options: options[secrets.SystemRandom(seed).randrange(len(options))]  # the same base each time
        return [structured(width, height, sentences[:count], pick) for count in range(len(sentences) + 1)]
    base = describe(style, secrets.choice)
    return [base] + [base + " " + " ".join(sentences[:count]) for count in range(1, len(sentences) + 1)]


def caption(prompt_tokens: int) -> int:
    """The caption length of the transformer for a prompt of this many tokens."""
    return -(-(QUERY + prompt_tokens) // PAD) * PAD


def draw(count_tokens, groups=GROUPS, avoid: frozenset[str] = frozenset()) -> list[Case]:
    """A case of each kind in each of ``groups``, each in another style where the kind has enough, with no hidden
    prompt among ``avoid``. ``count_tokens`` gives the token count of each prompt."""
    drawn = []
    for kind, width, height, tokens, styles, _ in KINDS:
        chosen = (secrets.SystemRandom().sample(styles, len(groups)) if len(styles) >= len(groups)
                  else styles * len(groups))
        drawn += [(group, kind, versions(style, width, height, tokens)) for group, style in zip(groups, chosen)]
    counts = iter(count_tokens([text for _, _, texts in drawn for text in texts]))
    sizes = {kind: (width, height, tokens) for kind, width, height, tokens, _, _ in KINDS}
    fits = [(group, [text for text in texts if caption(next(counts)) == sizes[kind][2]])
            for group, kind, texts in drawn]
    cases = []
    for (group, kind, _), prompt in zip(drawn, command.choose(fits, avoid)):
        width, height, tokens = sizes[kind]
        if prompt is None:
            raise SystemExit(f"No new prompt of kind {kind} has {tokens} caption tokens. Run it again.")
        cases.append(Case(f"{group[0]}{int(kind):02d}", prompt, secrets.randbelow(2**32), group, kind,
                          {"width": width, "height": height}))
    return cases


def count_tokens(prompts: list[str], modal: bool) -> list[int]:
    from harness.adapter import starting_code
    from harness.runners import LocalRunner, ModalRunner

    code = {path.name: path.read_text() for path in starting_code(TARGET).glob("*.py")}
    runner = ModalRunner(TARGET, "") if modal else LocalRunner("", TARGET)
    out = runner.python(COUNT_TOKENS, code | {"prompts.json": json.dumps(prompts)},
                        "{weights}/Ming-Image-0.2-Design/mllm", "{job}/prompts.json")
    return json.loads(out.strip().splitlines()[-1])


def table() -> str:
    lines = ["| Kind | Size | Image tokens | Caption tokens | Why |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {kind} | {width}×{height} | {image_tokens(width, height)} | {tokens} | {why} |"
              for kind, width, height, tokens, _, why in KINDS]
    return "\n".join(lines)


def image_tokens(width: int, height: int) -> int:
    """The image tokens of the transformer, before it pads them to a multiple of 32. Kind 8 is made at 1280×720."""
    width, height = (1280, 720) if (width, height) == (1920, 1080) else (width, height)
    return width // 16 * (height // 16)


def main(argv: list[str] | None = None) -> None:
    def drawn(groups, *, workload, modal, avoid):
        return draw(lambda prompts: count_tokens(prompts, modal), groups, avoid)

    command.main(TARGET, drawn, table, argv, modal="a sandbox counts the tokens of the prompts")


if __name__ == "__main__":
    main()
