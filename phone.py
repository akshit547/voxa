"""Turn a spoken phone number into digits, and digits back into speakable words.

Callers say numbers in many ways, and speech-to-text writes them in many ways:
  "98765 43210", "nine eight seven six five...", "double five", "ninety eight",
  "nau aath saat" (Hindi in Roman letters), "नौ आठ सात" (Devanagari words),
  "९८७६५" (Devanagari digits), "+91 98765-43210".
This is plain code (no AI), so the result is predictable and unit-tested.
"""

import re

# Single digits as words: English, Hindi in Roman letters, Hindi in Devanagari.
DIGIT_WORDS = {
    "zero": 0,
    "oh": 0,
    "o": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "shunya": 0,
    "shoonya": 0,
    "sunya": 0,
    "ek": 1,
    "do": 2,
    "teen": 3,
    "tin": 3,
    "char": 4,
    "chaar": 4,
    "paanch": 5,
    "panch": 5,
    "paach": 5,
    "panj": 5,
    "chhe": 6,
    "chhah": 6,
    "chah": 6,
    "che": 6,
    "cheh": 6,
    "chhai": 6,
    "saat": 7,
    "sat": 7,
    "aath": 8,
    "aat": 8,
    "ath": 8,
    "nau": 9,
    "nao": 9,
    "शून्य": 0,
    "जीरो": 0,
    "ज़ीरो": 0,
    "एक": 1,
    "दो": 2,
    "तीन": 3,
    "चार": 4,
    "पांच": 5,
    "पाँच": 5,
    "छह": 6,
    "छः": 6,
    "छे": 6,
    "छै": 6,
    "सात": 7,
    "आठ": 8,
    "नौ": 9,
}
# "double five" -> 55, "triple nine" -> 999
REPEAT_WORDS = {"double": 2, "triple": 3, "dabal": 2, "dubble": 2, "डबल": 2, "ट्रिपल": 3}
# English two-digit numbers, because people often say "ninety eight, seventy six..."
TEENS = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
TENS = {"twenty": 2, "thirty": 3, "forty": 4, "fifty": 5, "sixty": 6, "seventy": 7, "eighty": 8, "ninety": 9}

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

SPOKEN_EN = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
SPOKEN_HI = ["शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ"]


def spoken_to_digits(text: str) -> str:
    """Extract every digit the caller said, in order. Words we don't know are ignored."""
    # Split on spaces and punctuation (not on \\W: Hindi vowel signs count as \\W in Python).
    tokens = [t for t in re.split(r"[\s,.;:!?।\-–()+/]+", text.translate(DEVANAGARI_DIGITS).lower()) if t]
    out, repeat, i = [], 1, 0
    while i < len(tokens):
        tok = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        if tok in REPEAT_WORDS:
            repeat = REPEAT_WORDS[tok]
        elif tok.isdigit():
            out.append(tok * repeat if len(tok) == 1 else tok)
            repeat = 1
        elif tok in DIGIT_WORDS:
            out.append(str(DIGIT_WORDS[tok]) * repeat)
            repeat = 1
        elif tok in TEENS:
            out.append(str(TEENS[tok]))
        elif tok in TENS:
            # "ninety eight" -> 98, a lone "ninety" -> 90
            if nxt in DIGIT_WORDS and DIGIT_WORDS[nxt] > 0:
                out.append(f"{TENS[tok]}{DIGIT_WORDS[nxt]}")
                i += 1
            else:
                out.append(f"{TENS[tok]}0")
        i += 1
    return "".join(out)


def normalize_indian_mobile(text: str) -> str | None:
    """Return a 10-digit Indian mobile number, or None if the input isn't one.

    Accepts a +91 / 91 / 0 prefix. Indian mobile numbers start with 6, 7, 8 or 9.
    """
    digits = spoken_to_digits(text)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    return digits if re.fullmatch(r"[6-9]\d{9}", digits) else None


def read_back(digits: str, lang: str = "en") -> str:
    """Digits as words, grouped 5 + 5, for text-to-speech to read one digit at a time.

    Plain "9876543210" would be read as a huge number, so we spell each digit.
    """
    words = SPOKEN_HI if lang == "hi" else SPOKEN_EN
    spoken = [words[int(d)] for d in digits]
    return " ".join(spoken[:5]) + ", " + " ".join(spoken[5:])


def display(digits: str) -> str:
    """98765 43210"""
    return f"{digits[:5]} {digits[5:]}"
