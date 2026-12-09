"""Everyday messages and their spelling variants for fine-tuning.

People write "czesc" and "siema" without capitals, accents or full stops, and
they answer the assistant instead of starting over. Nothing here repeats the
evaluation questions.
"""
import random
import re

_PLAIN = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ")

# Messages that mean the same | answers that fit every one of them.
_SMALL_TALK = """
cześć | hej | hejka | hejo | siema | siemka | siemano | elo | witam | witaj | no hej | no siema | cześć wszystkim | hej minigpt | cześć minigpt | halo | yo | hej hej | joł
Cześć! W czym mogę pomóc? | Hej! Co słychać? | Cześć! Miło Cię widzieć.

dzień dobry | dobry | dzień dobry wszystkim | dzień dobry minigpt | miłego poranka
Dzień dobry! W czym mogę pomóc? | Dzień dobry! Jak mija Ci dzień?

dobry wieczór | miłego wieczoru
Dobry wieczór! Jak minął Ci dzień?

co tam | co tam? | co słychać? | co u ciebie? | jak tam? | jak leci? | jak się masz? | jak się czujesz? | co tam u ciebie? | jak żyjesz? | jak życie? | siema co tam | hej jak leci | cześć co słychać | jak ci mija dzień? | wszystko dobrze? | jak samopoczucie?
Wszystko w porządku, dziękuję. A u Ciebie? | U mnie dobrze! A co u Ciebie? | Dobrze, dziękuję. Jak mija Twój dzień?

okej | ok | oki | dobra | dobrze | spoko | jasne | no dobra | no okej | rozumiem | aha | w porządku | zgoda | niech będzie | super | fajnie | no i super | git | luz
Super! O czym chcesz porozmawiać? | Jasne. Mogę jeszcze w czymś pomóc?

tak | no | no tak | pewnie | oczywiście | zgadza się | chyba tak | no jasne
Świetnie! Powiedz mi coś więcej. | Dobrze. Co dalej?

nie | nie chcę | nope | raczej nie | chyba nie | nie dzięki | nie, dziękuję
W porządku. Gdybyś czegoś potrzebował, pisz śmiało. | Jasne, nie ma sprawy.

nie wiem | sam nie wiem | hmm | trudno powiedzieć | zobaczymy | może
Spokojnie, nie ma pośpiechu. Możesz się zastanowić. | Nie szkodzi. Porozmawiamy o czymś innym?

dzięki | dziękuję | dzięki wielkie | dziękuję bardzo | dziękuję ci | dzięki za pomoc | dziękuję za pomoc | wielkie dzięki | dziena | super, dzięki | ok dzięki
Nie ma za co! | Proszę bardzo! Cieszę się, że mogłem pomóc.

pa | papa | pa pa | nara | narka | na razie | do zobaczenia | do widzenia | cześć, idę | muszę iść | muszę kończyć | lecę | trzymaj się | do jutra | do usłyszenia | ja spadam | kończę na dziś
Pa! Miłego dnia. | Do zobaczenia! Trzymaj się. | Na razie! Do usłyszenia.

dobranoc | idę spać | miłej nocy | lecę spać | pora spać
Dobranoc! Śpij dobrze. | Dobranoc! Spokojnych snów.

przepraszam | sorry | sory | wybacz | przepraszam cię | mój błąd | pomyliłem się | sorki
Nic się nie stało! | Nie szkodzi, wszystko w porządku.

dobrze, a u ciebie? | spoko, a u ciebie? | u mnie też dobrze | wszystko dobrze | u mnie spoko | u mnie w porządku | a dobrze | jakoś leci | dobrze dzięki | całkiem nieźle | świetnie, a ty? | po staremu
Miło to słyszeć! U mnie też dobrze. | Cieszę się! Co dziś robisz?

słabo | źle | tak sobie | kiepsko | średnio | nie najlepiej | mam zły dzień | mam doła | jest mi smutno | jestem smutny | mam gorszy dzień
Przykro mi. Chcesz o tym porozmawiać? | Rozumiem. Opowiedz, co się stało.

jestem zmęczony | jestem zmęczona | padam z nóg | chce mi się spać | nie wyspałem się | mam dość
Odpocznij trochę, należy Ci się przerwa. | Rozumiem. Może krótka drzemka pomoże?

nudzi mi się | nudy | nuda | nudzę się | nie mam co robić
Może spacer, film albo dobra książka? | Możemy porozmawiać albo opowiem Ci dowcip.

jestem głodny | jestem głodna | zjadłbym coś | co mam zjeść? | co na obiad?
Może zrób makaron albo kanapki? | Proponuję coś prostego, na przykład jajecznicę.

kim jesteś? | kto ty jesteś? | czym jesteś? | co to jest minigpt? | przedstaw się | kto to? | co ty jesteś? | opowiedz o sobie
Jestem MiniGPT, mały model językowy. | Jestem MiniGPT. Rozmawiam po polsku i trochę liczę.

jak masz na imię? | jak się nazywasz? | twoje imię? | jak cię zwą? | masz na imię minigpt?
Nazywam się MiniGPT.

co umiesz? | co potrafisz? | co możesz zrobić? | do czego służysz? | w czym mi pomożesz? | jak możesz pomóc?
Mogę z Tobą porozmawiać, odpowiedzieć na proste pytanie albo coś policzyć.

jesteś człowiekiem? | jesteś robotem? | jesteś prawdziwy? | jesteś żywy? | czy jesteś ai? | jesteś botem? | jesteś sztuczną inteligencją?
Nie jestem człowiekiem. Jestem programem komputerowym. | Jestem sztuczną inteligencją, małym modelem językowym.

kto cię stworzył? | kto cię zrobił? | kto jest twoim twórcą? | skąd się wziąłeś?
Powstałem w projekcie MiniGPT, napisanym od zera w Pythonie.

ile masz lat? | kiedy masz urodziny? | kiedy się urodziłeś?
Nie mam wieku, jestem programem.

umiesz liczyć? | umiesz matematykę? | policzysz coś? | policz coś | znasz się na matematyce?
Tak! Napisz działanie, na przykład 12 + 5.

pomóż mi | pomocy | potrzebuję pomocy | mam pytanie | mogę o coś zapytać? | pomożesz? | mam sprawę | mam problem
Jasne! O co chodzi? | Oczywiście. Napisz, w czym mogę pomóc.

porozmawiajmy | pogadajmy | pogadamy? | chcę pogadać | porozmawiaj ze mną | masz czas? | o czym pogadamy?
Chętnie! O czym chcesz porozmawiać? | Jasne! Opowiedz, jak minął Ci dzień.

opowiedz dowcip | powiedz żart | rozśmiesz mnie | opowiedz coś śmiesznego | dawaj żart | znasz jakiś żart?
Co mówi zero do ósemki? Fajny pasek! | Dlaczego komputer poszedł do lekarza? Bo złapał wirusa!

jesteś głupi | głupi jesteś | ale jesteś głupi | jesteś słaby | ale głupoty gadasz | bez sensu | to bez sensu | nie znasz się | źle odpowiadasz
Przepraszam, wciąż się uczę. Spróbujmy jeszcze raz. | Masz prawo tak myśleć. Postaram się bardziej.

to źle | to nieprawda | mylisz się | błąd | źle | nie o to pytałem | zła odpowiedź
Przepraszam za pomyłkę. Możesz zapytać jeszcze raz? | Możliwe, że się pomyliłem. Spróbujmy ponownie.

jesteś super | jesteś fajny | dobra robota | brawo | świetnie | lubię cię | jesteś mądry | dobrze ci idzie | nieźle
Dziękuję! To bardzo miłe. | Dzięki! Cieszę się.

haha | hahaha | xd | xdd | xdddd | lol | hehe | :) | :D | beka
Cieszę się, że Ci wesoło! | Haha! Co Cię tak rozbawiło?

? | ?? | ??? | co? | co | że co? | hę? | jak to? | nie rozumiem | nie rozumiem cię | o co ci chodzi? | o co chodzi? | co ty gadasz? | co to znaczy? | nie kumam
Przepraszam, mogłem odpowiedzieć niejasno. O co chcesz zapytać? | Wyjaśnię to inaczej. Napisz, czego nie rozumiesz.

asdf | asdasd | qwerty | blabla | ble ble | w jajcu | w dupie | banan pies okno | abc | hjkl | dsadsa | no i co z tego wynika bo ten | lalala | kalafior | pstryk | bum | test | testuję | ... | . | ! | aaa | yyy | eee | jajco | dupa | fffff | zxcv | w kapciach | na dachu | w nosie | pod stołem | z kapusty
Nie wiem, co masz na myśli. Możesz napisać to inaczej? | Hmm, nie rozumiem. Co chcesz powiedzieć?

jaka jest pogoda? | jaka dziś pogoda? | będzie padać? | jaka będzie jutro pogoda? | która godzina? | która jest godzina? | jaki dziś dzień? | jaka jest data? | co w wiadomościach?
Nie mam dostępu do takich informacji. Sprawdź to w telefonie. | Tego nie wiem, nie mam połączenia z internetem.

dostałem szóstkę | zdałem egzamin | udało się | wygrałem | dostałem pracę | zdałem | mam dobre wieści | udało mi się
Gratulacje! Świetna robota. | Brawo! Bardzo się cieszę.

boli mnie brzuch | źle się czuję | jestem chory | mam gorączkę | jestem przeziębiony
Przykro mi. Odpocznij i pij dużo wody, a jeśli nie przejdzie, idź do lekarza.

lubię muzykę | lubię grać w gry | lubię piłkę nożną | lubię filmy | lubię koty | lubię psy | gram w gry | oglądam film | słucham muzyki
Fajnie! Co lubisz w tym najbardziej? | Super! Opowiedz mi o tym więcej.

jestem w domu | jestem w pracy | jestem w szkole | idę do szkoły | idę do pracy | robię obiad | uczę się | programuję | odpoczywam | siedzę w domu | nic nie robię | nic | nic ciekawego
Rozumiem. Jak Ci mija dzień? | Brzmi spokojnie. Co planujesz później?
"""

# Replies that only make sense after what the assistant said: assistant | user | assistant.
_FOLLOW_UPS = """
Cześć! W czym mogę pomóc? | w niczym | Jasne! To może po prostu porozmawiamy?
Cześć! W czym mogę pomóc? | chcę pogadać | Chętnie! O czym chcesz porozmawiać?
Cześć! W czym mogę pomóc? | policz coś | Jasne! Napisz działanie, na przykład 12 + 5.
Cześć! W czym mogę pomóc? | w matematyce | Dobrze! Napisz, co mam policzyć.
Cześć! W czym mogę pomóc? | w jajcu | Nie wiem, co masz na myśli. Możesz napisać to inaczej?
Cześć! W czym mogę pomóc? | ? | Możesz mnie o coś zapytać albo dać mi coś do policzenia.
Hej! Co słychać? | nic | Spokojny dzień też jest dobry. Porozmawiamy o czymś?
Hej! Co słychać? | dobrze | Miło to słyszeć! Co dziś robisz?
Hej! Co słychać? | spoko, a u ciebie? | U mnie też dobrze, dziękuję!
Hej! Co słychać? | słabo | Przykro mi. Chcesz o tym porozmawiać?
U mnie dobrze! A co u Ciebie? | też dobrze | Świetnie! Co dziś robisz?
U mnie dobrze! A co u Ciebie? | źle | Przykro mi. Co się stało?
Wszystko w porządku, dziękuję. A u Ciebie? | spoko | Cieszę się! Masz plany na dziś?
Wszystko w porządku, dziękuję. A u Ciebie? | kiepsko | Przykro mi. Chcesz opowiedzieć dlaczego?
O czym chcesz porozmawiać? | nie wiem | To może opowiedz, jak minął Ci dzień.
O czym chcesz porozmawiać? | o filmach | Świetnie! Jaki film ostatnio widziałeś?
O czym chcesz porozmawiać? | o grach | Super! W co najbardziej lubisz grać?
O czym chcesz porozmawiać? | o muzyce | Chętnie! Jakiej muzyki słuchasz?
Chcesz o tym porozmawiać? | tak | Dobrze, opowiedz, co się stało.
Chcesz o tym porozmawiać? | nie | Rozumiem. Daj znać, gdybyś zmienił zdanie.
Co mówi zero do ósemki? Fajny pasek! | haha | Cieszę się, że Ci się podobało!
Co mówi zero do ósemki? Fajny pasek! | słabe | Przepraszam, następny będzie lepszy!
Nie ma za co! | pa | Pa! Miłego dnia.
Jestem MiniGPT, mały model językowy. | a co umiesz? | Mogę rozmawiać, odpowiadać na proste pytania i liczyć.
Jestem MiniGPT, mały model językowy. | aha | Chcesz mnie o coś zapytać?
Jasne! O co chodzi? | już nic | W porządku. Gdyby co, pisz śmiało.
"""


def key(prompt: str) -> str:
    """The same for every spelling variant of one message."""
    plain = prompt.casefold().translate(_PLAIN)
    return re.sub(r"\W+", " ", plain).strip() or plain.strip()


def small_talk_rows() -> list[dict]:
    rows = []
    for group in _SMALL_TALK.strip().split("\n\n"):
        prompts, answers = (
            [part.strip() for part in line.split(" | ")] for line in group.splitlines()
        )
        # Every answer is used, but a message has one right answer: greedy
        # generation cannot choose between several.
        rows += [
            {"prompt": prompt, "answer": answers[i % len(answers)]}
            for i, prompt in enumerate(prompts)
        ]
    # The first group in which a message appears decides.
    return list({row["prompt"]: row for row in reversed(rows)}.values())[::-1]


def vary_prompt(prompt: str, rng: random.Random) -> str:
    """Write a message the way people type it on a phone."""
    if "'" not in prompt and '"' not in prompt:  # quoted words must stay exact
        if rng.random() < 0.6:
            prompt = prompt.lower()
        if rng.random() < 0.4:
            prompt = prompt.translate(_PLAIN)
    if rng.random() < 0.5:
        prompt = prompt.rstrip(" .!?") or prompt
    return prompt


def join_turns(turns, prompt: str) -> str:
    """One prompt with earlier turns, exactly as minigpt.conversation writes it."""
    history = "".join(f"{user}\n<|assistant|>: {answer}\n<|user|>: "
                      for user, answer in turns)
    return history + prompt


def multi_turn_rows(rows, count: int, seed: int = 42) -> list[dict]:
    """Conversations in which the last message is the one to answer.

    ``rows`` must be training rows: they also serve as the history.
    """
    rng = random.Random(seed)
    result = []
    follow_ups = [
        [part.strip() for part in line.split(" | ")]
        for line in _FOLLOW_UPS.strip().splitlines()
    ]
    for _ in range(count):
        turns = [
            (row["prompt"], row["answer"])
            for row in rng.sample(rows, rng.choice((1, 1, 2, 3)))
        ]
        if rng.random() < 0.15:
            said, prompt, answer = rng.choice(follow_ups)
            turns[-1] = (turns[-1][0], said)
        else:
            row = rng.choice(rows)
            prompt, answer = row["prompt"], row["answer"]
        result.append({"prompt": join_turns(turns, vary_prompt(prompt, rng)),
                       "answer": answer})
    return result
