"""Write the further texts of issue 294 beside this script: texts.py, from the root of the repository.

Prose and conversation of about 10,000 tokens that differ in language and subject from the inputs of the
Qwen3.5 report. The sources are the documents and the test fixtures of this repository.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).parent / "texts"
FIXTURES = ROOT / "modules/apple-m5-pro/qwen3.5/compute/tests/fixtures"
USER, REPLY, END = "<|im_start|>user\n", "<|im_start|>assistant\n", "<|im_end|>\n"
ANSWER = END + REPLY + "<think>\n\n</think>\n\n"

novel = (FIXTURES / "quijote_3000.txt").read_text() + "\n" + (FIXTURES / "quijote_deep_3000.txt").read_text()
guides = "\n\n".join((ROOT / p).read_text() for p in ("docs/architecture/embeddings.md", "docs/architecture/qwen35-metal.md"))


def turns(paragraphs, first, others, last):
    chat = "".join(USER + (first if i == 0 else others[i % len(others)]) + END + REPLY + p + END for i, p in enumerate(paragraphs))
    return chat + USER + last + ANSWER


def grouped(text, size):
    out = [""]
    for paragraph in text.split("\n\n"):
        if len(out[-1]) > size: out.append("")
        out[-1] += ("\n\n" if out[-1] else "") + paragraph.strip()
    return [p for p in out if p]


OUT.mkdir(exist_ok=True)
for name, text in {
    "prose-novel": USER + "Estos son dos fragmentos de una novela.\n\n" + novel
        + "\n\nEscribe el capítulo siguiente de esta novela en español, en prosa continua y con la voz del original. Extiéndete unas 4.000 palabras." + ANSWER,
    "prose-essay": USER + guides
        + "\n\nWrite a long essay of about 4,000 words that explains these documents to a curious reader without technical training. Use continuous prose, without lists, tables or code." + ANSWER,
    "conversation-novel": turns(grouped(novel, 700), "Cuéntame la historia poco a poco. ¿Cómo empieza?",
        ["¿Y qué pasó después?", "Sigue, por favor. ¿Qué dijo entonces?", "¿Cómo terminó aquello?"],
        "Ahora hablemos nosotros de la historia. Escribe un diálogo largo entre un lector y un librero que comentan estos episodios, con cien preguntas y respuestas."),
    "conversation-guide": turns(grouped(guides, 1200), "I am new to this project. Where do I start?",
        ["What comes next?", "Can you tell me more about that part?", "And how does the rest work?"],
        "Write an interview of 100 questions and answers between a journalist and the author of this project about why it was made this way. Use two or more natural sentences for each answer."),
}.items():
    (OUT / f"{name}.txt").write_text(text)
