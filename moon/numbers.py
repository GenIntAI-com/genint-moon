"""Numbers written with digits -> number words, before the text goes to the model. The model reads letters, so digits
must be written out first. Rules only, standard library only. Hindi uses the Indian system (सौ, हजार, लाख, करोड़, अरब); English uses
thousand / million / billion.

  12 59        -> बारह उनसठ                  | twelve fifty nine
  1,25,000     -> एक लाख पच्चीस हजार         | one hundred twenty five thousand
  3.75         -> तीन दशमलव सात पांच          | three point seven five
  45%          -> पैंतालीस प्रतिशत             | forty five percent
  12:59        -> बारह उनसठ                  | twelve fifty nine
  007, numbers with more than 11 digits -> digit by digit
Devanagari digits (०-९) are read like 0-9. Not handled (read as plain numbers): dates, ordinals (1st), money signs, fractions (1/2)."""
import re

HI = ("शून्य एक दो तीन चार पांच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पन्द्रह सोलह सत्रह अठारह उन्नीस बीस "
      "इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस "
      "इकतालीस बयालीस तैंतालीस चौवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ "
      "इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी अस्सी "
      "इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पंचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे").split()
assert len(HI) == 100
HI_UNITS = ((10 ** 9, "अरब"), (10 ** 7, "करोड़"), (10 ** 5, "लाख"), (10 ** 3, "हजार"), (100, "सौ"))
EN_1 = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
EN_10 = "- - twenty thirty forty fifty sixty seventy eighty ninety".split()
EN_UNITS = ((10 ** 9, "billion"), (10 ** 6, "million"), (10 ** 3, "thousand"), (100, "hundred"))
WORDS = {"hi": {"point": "दशमलव", "percent": "प्रतिशत"}, "en": {"point": "point", "percent": "percent"}}
MAX_DIGITS = 11  # 99,99,99,99,999 (Hindi) / 99,999,999,999 (English); longer runs are read digit by digit
DEVA = str.maketrans("०१२३४५६७८९", "0123456789")
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?%?")


def cardinal(n: int, lang: str) -> str:
    """0 <= n < 10 ** 11 -> words."""
    if lang == "hi":
        if n < 100:
            return HI[n]
        for v, w in HI_UNITS:
            if n >= v:
                return f"{cardinal(n // v, lang)} {w}" + (f" {cardinal(n % v, lang)}" if n % v else "")
    if n < 20:
        return EN_1[n]
    if n < 100:
        return EN_10[n // 10] + (f" {EN_1[n % 10]}" if n % 10 else "")
    for v, w in EN_UNITS:
        if n >= v:
            return f"{cardinal(n // v, lang)} {w}" + (f" {cardinal(n % v, lang)}" if n % v else "")


def spell(digits: str, lang: str) -> str:
    return " ".join(cardinal(int(d), lang) for d in digits)


def number_words(tok: str, lang: str) -> str:
    """One matched number (digits, optional thousands commas, optional decimal part, optional %) -> words."""
    pct = tok.endswith("%"); tok = tok.rstrip("%").rstrip(","); whole, _, frac = tok.partition(".")
    whole = whole.replace(",", "")
    out = spell(whole, lang) if (len(whole) > 1 and whole[0] == "0") or len(whole) > MAX_DIGITS else cardinal(int(whole), lang)
    if frac:
        out += f" {WORDS[lang]['point']} {spell(frac, lang)}"
    return out + (f" {WORDS[lang]['percent']}" if pct else "")


def digits_to_words(text: str, lang: str):
    """-> (text with every number written as words, list of (number as written, words) in order)."""
    assert lang in WORDS
    text = re.sub(r"(?<=\d):(?=\d)", " ", text.translate(DEVA)); done = []

    def rep(m):
        tok = m.group(0); tail = ""
        while tok[-1] in ",":  # a comma after the number is punctuation, not part of it
            tok, tail = tok[:-1], tok[-1] + tail
        w = number_words(tok, lang); done.append((tok, w))
        a = " " if m.start() and text[m.start() - 1].isalnum() else ""; e = m.start() + len(tok)
        return a + w + ("" if tail or e >= len(text) or not text[e].isalnum() else " ") + tail
    return NUM.sub(rep, text), done
