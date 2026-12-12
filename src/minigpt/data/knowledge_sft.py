"""Basic general knowledge for fine-tuning: every fact in several wordings.

The facts are tables in sft_data/wiedza/; add a fact by adding a line to a
table or a block to fakty.txt. This module only words the questions.
"""
import random

from minigpt.data.chat_sft import key
from minigpt.data.sft_files import read_table

_MONTH_LENGTHS = (31, 0, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
_ORDINALS = ("pierwszy", "drugi", "trzeci", "czwarty", "piąty", "szósty", "siódmy",
             "ósmy", "dziewiąty", "dziesiąty", "jedenasty", "dwunasty")


# The model cannot know these; saying so beats making something up.
_UNKNOWN_QUESTIONS = (
    "kiedy urodził się {}?", "ile lat ma {}?", "gdzie mieszka {}?",
    "kim jest {}?", "jaki numer telefonu ma {}?",
)
_UNKNOWN_NAMES = (
    "Marek Borowiec", "Anna Kłosek", "Piotr Zając", "pan Kowalski", "mój sąsiad",
    "mój brat", "Janusz Trąbka", "Ewa Malinka", "mój kolega", "Tomek z klasy",
)


def _lines(text):
    return [[part.strip() for part in line.split("|")] for line in text.strip().splitlines()]


def _items(text):
    return [item.strip().split("|") for item in text.strip().split(";")]


def _first_upper(text):
    return text[0].upper() + text[1:]


def _countries():
    for name, of, capital, where, language in _lines(read_table("wiedza/kraje.txt")):
        many = name.startswith("+")
        name = name.lstrip("+")
        lies, is_ = ("leżą", "są") if many else ("leży", "jest")
        plural_capital = capital in ("Ateny", "Helsinki")
        capital_is = "są" if plural_capital else "jest"
        lies_where = f"{name} {lies} {where}."
        yield [f"gdzie {lies} {name}?", f"gdzie {is_} {name}?",
               f"gdzie znajduj{'ą' if many else 'e'} się {name}?",
               f"w jakiej części świata {lies} {name}?",
               f"na jakim kontynencie {lies} {name}?", f"powiedz, gdzie {lies} {name}"], lies_where
        yield [f"jaka jest stolica {of}?", f"stolica {of}?", f"podaj stolicę {of}",
               f"jakie miasto jest stolicą {of}?", f"co jest stolicą {of}?",
               f"znasz stolicę {of}?"], f"Stolicą {of} {capital_is} {capital}."
        if capital not in (name, "Waszyngton") and name != "Polska":
            yield [f"stolicą jakiego kraju {capital_is} {capital}?", f"{capital} to stolica czego?",
                   f"gdzie {'leżą' if plural_capital else 'leży'} {capital}?"], f"{capital} to stolica {of}."
        if language != "-":
            answer = (f"Językami urzędowymi {of} są {language}." if " i " in language
                      else f"Językiem urzędowym {of} jest {language}.")
            yield [f"jaki jest język urzędowy {of}?", f"jaki język jest urzędowy dla {of}?",
                   f"podaj język urzędowy {of}", f"jakim językiem mówią mieszkańcy {of}?",
                   f"w jakim języku mówią mieszkańcy {of}?",
                   f"jakim językiem posługują się mieszkańcy {of}?"], answer
    yield ["stolicą jakiego kraju jest Waszyngton?",
           "Waszyngton to stolica czego?"], "Waszyngton to stolica Stanów Zjednoczonych."


def _places_and_people():
    for place, answer in _lines(read_table("wiedza/miejsca.txt")):
        lies = "leżą" if " leżą " in answer else "leży"
        is_ = "są" if lies == "leżą" else "jest"
        yield [f"gdzie {lies} {place}?", f"gdzie {is_} {place}?",
               f"gdzie znajduj{'ą' if is_ == 'są' else 'e'} się {place}?"], answer
    for person, answer in _lines(read_table("wiedza/ludzie.txt")):
        verb = "była" if " była " in answer else "był"
        yield [f"kim {verb} {person}?", f"kto to {verb} {person}?", f"kim jest {person}?",
               f"{person} kto to?", f"co wiesz o osobie {person}?"], answer


def _language():
    for polish, english in _items(read_table("wiedza/slowka.txt")):
        yield [f"jak jest po angielsku '{polish}'?", f"jak jest {polish} po angielsku?",
               f"przetłumacz '{polish}' na angielski", f"{polish} po angielsku",
               f"jak powiedzieć {polish} po angielsku?",
               f"jak przetłumaczyć '{polish}' na angielski?"], f"{_first_upper(english)}."
        yield [f"co znaczy '{english}'?", f"co znaczy {english} po polsku?",
               f"przetłumacz '{english}'", f"{english} po polsku",
               f"jak po polsku jest '{english}'?", f"przetłumacz '{english}' na polski",
               f"co oznacza po polsku słowo '{english}'?",
               f"jak przetłumaczyć '{english}' na polski?"], f"{_first_upper(polish)}."
    for pair in _items(read_table("wiedza/przeciwienstwa.txt")):
        for word, opposite in (pair, pair[::-1]):
            yield [f"jakie jest przeciwieństwo słowa '{word}'?", f"przeciwieństwo {word}",
                   f"co jest przeciwieństwem słowa {word}?",
                   f"jaki wyraz jest przeciwny do '{word}'?"], f"{_first_upper(opposite)}."
    for word, first, second in _lines(read_table("wiedza/synonimy.txt")):
        yield [f"podaj synonim słowa '{word}'", f"podaj inne słowo na '{word}'",
               f"jakie jest inne słowo na '{word}'?", f"synonim słowa {word}",
               f"co znaczy to samo co '{word}'?", f"wyraz bliskoznaczny do '{word}'"
               ], f"{_first_upper(first)} lub {second}."
    for word, plural in _lines(read_table("wiedza/liczba_mnoga.txt")):
        yield [f"zrób liczbę mnogą od '{word}'", f"jaka jest liczba mnoga słowa '{word}'?",
               f"liczba mnoga od {word}", f"jak brzmi '{word}' w liczbie mnogiej?",
               f"podaj liczbę mnogą słowa '{word}'"], f"{_first_upper(plural)}."
    for word, sentence in _lines(read_table("wiedza/zdania.txt")):
        yield [f"ułóż zdanie ze słowem '{word}'", f"ułóż krótkie zdanie ze słowem '{word}'",
               f"napisz zdanie ze słowem {word}", f"użyj słowa '{word}' w zdaniu"
               ], sentence


def _animals():
    by_sound = {}
    for name, sound, young, legs, food in _lines(read_table("wiedza/zwierzeta.txt")):
        big = _first_upper(name)
        if sound != "-":
            by_sound.setdefault(sound, []).append(big)
            yield [f"co robi {name}?", f"jak robi {name}?", f"jaki dźwięk wydaje {name}?"
                   ], f"{big} {sound}."
        if young != "-":
            yield [f"jak nazywa się młode zwierzęcia {name}?", f"jak nazywa się małe zwierzę, gdy dorosłe to {name}?"
                   ], f"Młode nazywa się {young}."
        noun = "nogi" if legs in "24" else "nóg"
        yield [f"ile nóg ma {name}?", f"ile {name} ma nóg?", f"ile łap ma {name}?",
               f"na ilu nogach chodzi {name}?", f"na ilu łapach chodzi {name}?",
               f"ile kończyn ma {name}?"], f"{big} ma {legs} {noun}."
        if food != "-":
            yield [f"co je {name}?", f"czym się żywi {name}?", f"co lubi jeść {name}?"], food
    for sound, names in by_sound.items():
        if len(names) == 1:
            yield [f"kto {sound}?", f"które zwierzę {sound}?", f"co to za zwierzę, które {sound}?",
                   f"jakie zwierzę {sound}?", f"jakie zwierzę tak {sound}?"
                   ], f"{names[0]} {sound}."


def _calendar():
    for items, word, what in ((_items(read_table("wiedza/dni.txt")), "dzień", "dniu"),
                              (_items(read_table("wiedza/miesiace.txt")), "miesiąc", "miesiącu")):
        for i, (name, after, before) in enumerate(items):
            following, previous = items[(i + 1) % len(items)], items[i - 1]
            yield [f"jaki {word} jest po {after}?", f"co jest po {after}?",
                   f"co następuje po {after}?"], f"Po {after} jest {following[0]}."
            yield [f"jaki {word} jest przed {before}?", f"co jest przed {before}?"
                   ], f"Przed {before} jest {previous[0]}."
            yield [f"po jakim {what} jest {name}?", f"po czym jest {name}?"
                   ], f"{_first_upper(name)} jest po {previous[1]}."
            if word == "miesiąc":
                length = _MONTH_LENGTHS[i]
                yield [f"ile dni ma {name}?", f"ile {name} ma dni?"], (
                    f"{_first_upper(name)} ma {length} dni." if length
                    else "Luty ma 28 dni, a w roku przestępnym 29.")
                yield [f"który miesiąc to {name}?", f"którym miesiącem roku jest {name}?"
                       ], f"{_first_upper(name)} to {_ORDINALS[i]} miesiąc roku."


def _facts():
    for group in read_table("wiedza/fakty.txt").strip().split("\n\n"):
        questions, answer = group.splitlines()
        yield [question.strip() for question in questions.split(" | ")], answer.strip()


def _unknown():
    rng = random.Random(7)
    for name in _UNKNOWN_NAMES:
        yield [q.format(name) for q in rng.sample(_UNKNOWN_QUESTIONS, 3)], \
            "Tego nie wiem, nie znam tej osoby."


def knowledge_rows(excluded=()):
    """Return (training, validation) rows; validation has new wordings only.

    Prompts in ``excluded`` are skipped, so evaluation stays honest.
    """
    rng = random.Random(42)
    seen = {key(prompt) for prompt in excluded}
    training, validation = [], []
    for source in (_facts, _countries, _places_and_people, _language, _animals,
                   _calendar, _unknown):
        for questions, answer in source():
            rows = []
            for question in questions:
                if key(question) not in seen:
                    seen.add(key(question))
                    rows.append({"prompt": _first_upper(question), "answer": answer})
            # The fact is still taught, only this wording is not.
            if len(rows) >= 4 and rng.random() < 0.3:
                validation.append(rows.pop(rng.randrange(1, len(rows))))
            training += rows
    return training, validation
