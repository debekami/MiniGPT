"""Basic general knowledge for fine-tuning: every fact in several wordings.

Add a fact by adding a line to a table or a group to ``_FACTS``.
"""
import random

from minigpt.data.chat_sft import key

# name | genitive | capital | where | official language ("-" skips); "+" marks a plural name
_COUNTRIES = """
Polska | Polski | Warszawa | w Europie Środkowej | polski
+Niemcy | Niemiec | Berlin | w Europie, na zachód od Polski | niemiecki
Francja | Francji | Paryż | w Europie Zachodniej | francuski
Hiszpania | Hiszpanii | Madryt | w południowo-zachodniej Europie | hiszpański
Portugalia | Portugalii | Lizbona | w południowo-zachodniej Europie | portugalski
+Włochy | Włoch | Rzym | w południowej Europie | włoski
Grecja | Grecji | Ateny | w południowej Europie | grecki
Wielka Brytania | Wielkiej Brytanii | Londyn | na wyspach w północno-zachodniej Europie | -
Irlandia | Irlandii | Dublin | na wyspie w północno-zachodniej Europie | irlandzki i angielski
Islandia | Islandii | Reykjavík | na wyspie na północnym Atlantyku | islandzki
Norwegia | Norwegii | Oslo | w północnej Europie | norweski
Szwecja | Szwecji | Sztokholm | w północnej Europie | szwedzki
Finlandia | Finlandii | Helsinki | w północnej Europie | fiński i szwedzki
Dania | Danii | Kopenhaga | w północnej Europie | duński
Holandia | Holandii | Amsterdam | w Europie Zachodniej | niderlandzki
Belgia | Belgii | Bruksela | w Europie Zachodniej | -
Luksemburg | Luksemburga | Luksemburg | w Europie Zachodniej | -
Szwajcaria | Szwajcarii | Berno | w Europie, w Alpach | -
Austria | Austrii | Wiedeń | w Europie Środkowej | niemiecki
+Czechy | Czech | Praga | w Europie Środkowej | czeski
Słowacja | Słowacji | Bratysława | w Europie Środkowej | słowacki
+Węgry | Węgier | Budapeszt | w Europie Środkowej | węgierski
Słowenia | Słowenii | Lublana | w Europie Środkowej | słoweński
Chorwacja | Chorwacji | Zagrzeb | w południowej Europie, nad Adriatykiem | chorwacki
Serbia | Serbii | Belgrad | w południowo-wschodniej Europie | serbski
Rumunia | Rumunii | Bukareszt | w południowo-wschodniej Europie | rumuński
Bułgaria | Bułgarii | Sofia | w południowo-wschodniej Europie | bułgarski
Albania | Albanii | Tirana | w południowo-wschodniej Europie | albański
Ukraina | Ukrainy | Kijów | w Europie Wschodniej | ukraiński
Białoruś | Białorusi | Mińsk | w Europie Wschodniej | białoruski i rosyjski
Litwa | Litwy | Wilno | w Europie, nad Morzem Bałtyckim | litewski
Łotwa | Łotwy | Ryga | w Europie, nad Morzem Bałtyckim | łotewski
Estonia | Estonii | Tallinn | w Europie, nad Morzem Bałtyckim | estoński
Rosja | Rosji | Moskwa | w Europie i w Azji | rosyjski
Turcja | Turcji | Ankara | w Azji i częściowo w Europie | turecki
Egipt | Egiptu | Kair | w północno-wschodniej Afryce | arabski
Maroko | Maroka | Rabat | w północno-zachodniej Afryce | -
Kenia | Kenii | Nairobi | we wschodniej Afryce | suahili i angielski
Nigeria | Nigerii | Abudża | w zachodniej Afryce | angielski
Etiopia | Etiopii | Addis Abeba | we wschodniej Afryce | -
+Chiny | Chin | Pekin | we wschodniej Azji | chiński
Japonia | Japonii | Tokio | na wyspach we wschodniej Azji | japoński
Korea Południowa | Korei Południowej | Seul | we wschodniej Azji | koreański
+Indie | Indii | Nowe Delhi | w południowej Azji | hindi i angielski
Tajlandia | Tajlandii | Bangkok | w południowo-wschodniej Azji | tajski
Wietnam | Wietnamu | Hanoi | w południowo-wschodniej Azji | wietnamski
Mongolia | Mongolii | Ułan Bator | w Azji, między Rosją a Chinami | mongolski
Kazachstan | Kazachstanu | Astana | w Azji Środkowej | -
+Stany Zjednoczone | Stanów Zjednoczonych | Waszyngton | w Ameryce Północnej | -
USA | USA | Waszyngton | w Ameryce Północnej | -
Kanada | Kanady | Ottawa | w Ameryce Północnej | angielski i francuski
Meksyk | Meksyku | Meksyk | w Ameryce Północnej | -
Kuba | Kuby | Hawana | na wyspie na Morzu Karaibskim | hiszpański
Brazylia | Brazylii | Brasília | w Ameryce Południowej | portugalski
Argentyna | Argentyny | Buenos Aires | w Ameryce Południowej | -
Chile | Chile | Santiago | w Ameryce Południowej | -
Peru | Peru | Lima | w Ameryce Południowej | -
Kolumbia | Kolumbii | Bogota | w Ameryce Południowej | -
Australia | Australii | Canberra | na półkuli południowej, na kontynencie o tej samej nazwie | -
Nowa Zelandia | Nowej Zelandii | Wellington | na wyspach na Oceanie Spokojnym | -
"""

# place | where it is
_PLACES = """
Warszawa | Warszawa leży w środkowej Polsce, nad Wisłą.
Kraków | Kraków leży na południu Polski, nad Wisłą.
Gdańsk | Gdańsk leży na północy Polski, nad Morzem Bałtyckim.
Gdynia | Gdynia leży na północy Polski, nad Morzem Bałtyckim.
Sopot | Sopot leży na północy Polski, nad Morzem Bałtyckim.
Poznań | Poznań leży w zachodniej Polsce, nad Wartą.
Wrocław | Wrocław leży w południowo-zachodniej Polsce, nad Odrą.
Łódź | Łódź leży w środkowej Polsce.
Szczecin | Szczecin leży w północno-zachodniej Polsce, nad Odrą.
Lublin | Lublin leży we wschodniej Polsce.
Białystok | Białystok leży w północno-wschodniej Polsce.
Katowice | Katowice leżą na południu Polski, na Śląsku.
Rzeszów | Rzeszów leży w południowo-wschodniej Polsce.
Toruń | Toruń leży w północnej Polsce, nad Wisłą.
Bydgoszcz | Bydgoszcz leży w północnej Polsce.
Olsztyn | Olsztyn leży w północno-wschodniej Polsce.
Kielce | Kielce leżą w południowo-środkowej Polsce.
Opole | Opole leży w południowo-zachodniej Polsce, nad Odrą.
Zakopane | Zakopane leży na południu Polski, w Tatrach.
Częstochowa | Częstochowa leży na południu Polski.
Nowy Jork | Nowy Jork leży w Stanach Zjednoczonych.
Barcelona | Barcelona leży w Hiszpanii.
Mediolan | Mediolan leży we Włoszech.
Wenecja | Wenecja leży we Włoszech.
Monachium | Monachium leży w Niemczech.
Wieża Eiffla | Wieża Eiffla stoi w Paryżu.
Koloseum | Koloseum stoi w Rzymie.
Big Ben | Big Ben stoi w Londynie.
Statua Wolności | Statua Wolności stoi w Nowym Jorku.
Wawel | Wawel znajduje się w Krakowie.
Giewont | Giewont znajduje się w Tatrach.
Mount Everest | Mount Everest znajduje się w Himalajach, w Azji.
Sahara | Sahara leży w północnej Afryce.
Antarktyda | Antarktyda leży wokół bieguna południowego.
Grenlandia | Grenlandia leży w Ameryce Północnej, na dalekiej północy.
Morze Bałtyckie | Morze Bałtyckie leży na północy Europy.
Bałtyk | Bałtyk to morze na północy Europy.
Śląsk | Śląsk leży w południowo-zachodniej Polsce.
"""

# name | who it was
_PEOPLE = """
Mikołaj Kopernik | Mikołaj Kopernik był polskim astronomem. Odkrył, że Ziemia krąży wokół Słońca.
Fryderyk Chopin | Fryderyk Chopin był polskim kompozytorem i pianistą.
Adam Mickiewicz | Adam Mickiewicz był polskim poetą. Napisał „Pana Tadeusza”.
Juliusz Słowacki | Juliusz Słowacki był polskim poetą.
Henryk Sienkiewicz | Henryk Sienkiewicz był polskim pisarzem i laureatem Nagrody Nobla.
Bolesław Prus | Bolesław Prus był polskim pisarzem. Napisał „Lalkę”.
Maria Skłodowska-Curie | Maria Skłodowska-Curie była uczoną. Odkryła polon i rad.
Jan Paweł II | Jan Paweł II był papieżem z Polski.
Mieszko I | Mieszko I był pierwszym historycznym władcą Polski.
Bolesław Chrobry | Bolesław Chrobry był pierwszym królem Polski.
Kazimierz Wielki | Kazimierz Wielki był królem Polski.
Józef Piłsudski | Józef Piłsudski był polskim politykiem i marszałkiem.
Tadeusz Kościuszko | Tadeusz Kościuszko był polskim generałem i przywódcą powstania.
Jan Matejko | Jan Matejko był polskim malarzem.
Wisława Szymborska | Wisława Szymborska była polską poetką i laureatką Nagrody Nobla.
Stanisław Lem | Stanisław Lem był polskim pisarzem science fiction.
Albert Einstein | Albert Einstein był fizykiem. Stworzył teorię względności.
Isaac Newton | Isaac Newton był angielskim fizykiem. Opisał prawo grawitacji.
Krzysztof Kolumb | Krzysztof Kolumb był żeglarzem. Dopłynął do Ameryki w 1492 roku.
Leonardo da Vinci | Leonardo da Vinci był włoskim malarzem i wynalazcą.
William Szekspir | William Szekspir był angielskim pisarzem. Napisał „Romea i Julię”.
Napoleon | Napoleon był cesarzem Francuzów.
Juliusz Cezar | Juliusz Cezar był wodzem i politykiem starożytnego Rzymu.
Kleopatra | Kleopatra była królową Egiptu.
Neil Armstrong | Neil Armstrong był pierwszym człowiekiem na Księżycu.
Jurij Gagarin | Jurij Gagarin był pierwszym człowiekiem w kosmosie.
Mozart | Mozart był austriackim kompozytorem.
Beethoven | Beethoven był niemieckim kompozytorem.
Karol Darwin | Karol Darwin był przyrodnikiem. Opisał ewolucję.
Thomas Edison | Thomas Edison był amerykańskim wynalazcą.
"""

# Polish | English
_WORDS = """
pies|dog;kot|cat;dom|house;drzewo|tree;woda|water;chleb|bread;mleko|milk;jabłko|apple;książka|book;szkoła|school;samochód|car;słońce|sun;księżyc|moon;gwiazda|star;ręka|hand;noga|leg;głowa|head;oko|eye;serce|heart;matka|mother;ojciec|father;brat|brother;siostra|sister;dziecko|child;przyjaciel|friend;miłość|love;czas|time;dzień|day;noc|night;tydzień|week;miesiąc|month;rok|year;miasto|city;ulica|street;okno|window;drzwi|door;stół|table;krzesło|chair;łóżko|bed;telefon|phone;komputer|computer;muzyka|music;praca|work;pieniądze|money;jedzenie|food;kawa|coffee;herbata|tea;ser|cheese;jajko|egg;ryba|fish;ptak|bird;koń|horse;krowa|cow;świnia|pig;mysz|mouse;lew|lion;morze|sea;góra|mountain;rzeka|river;las|forest;kwiat|flower;deszcz|rain;śnieg|snow;wiatr|wind;ogień|fire;ziemia|earth;czerwony|red;niebieski|blue;zielony|green;żółty|yellow;czarny|black;biały|white;duży|big;mały|small;dobry|good;zły|bad;nowy|new;stary|old;szybki|fast;wolny|slow;zimny|cold;szczęśliwy|happy;smutny|sad;jeden|one;dwa|two;trzy|three;cztery|four;pięć|five;dziesięć|ten;tak|yes;nie|no;dziękuję|thank you;cześć|hi
"""

_OPPOSITES = """
duży|mały;gruby|chudy;wysoki|niski;długi|krótki;szybki|wolny;ciepły|zimny;gorący|lodowaty;dobry|zły;ładny|brzydki;młody|stary;jasny|ciemny;czysty|brudny;mokry|suchy;pełny|pusty;twardy|miękki;lekki|ciężki;łatwy|trudny;głośny|cichy;wesoły|smutny;bogaty|biedny;mądry|głupi;silny|słaby;drogi|tani;szeroki|wąski;słodki|gorzki;ostry|tępy;odważny|tchórzliwy;otwarty|zamknięty;pierwszy|ostatni;dzień|noc;góra|dół;przód|tył;prawda|kłamstwo;początek|koniec;wojna|pokój;lato|zima;lewo|prawo;tak|nie;dużo|mało;blisko|daleko;wcześnie|późno;zawsze|nigdy;nad|pod
"""

# animal | sound | its young | legs | food
_ANIMALS = """
pies | szczeka | szczeniak | 4 | Pies je głównie mięso i karmę.
kot | miauczy | kociak | 4 | Kot je głównie mięso.
krowa | muczy | cielę | 4 | Krowa je trawę i siano.
koń | rży | źrebię | 4 | Koń je trawę, siano i owies.
świnia | chrumka | prosię | 4 | Świnia je prawie wszystko.
owca | beczy | jagnię | 4 | Owca je trawę.
koza | meczy | koźlę | 4 | Koza je trawę i liście.
kura | gdacze | kurczak | 2 | Kura je ziarno i robaki.
kaczka | kwacze | kaczątko | 2 | Kaczka je rośliny i małe zwierzęta wodne.
gęś | gęga | gąska | 2 | Gęś je trawę i ziarno.
kogut | pieje | - | 2 | Kogut je ziarno i robaki.
lew | ryczy | lwiątko | 4 | Lew je mięso.
wilk | wyje | wilczek | 4 | Wilk je mięso.
żaba | kumka | kijanka | 4 | Żaba je owady.
pszczoła | bzyczy | - | 6 | Pszczoła je nektar i pyłek kwiatów.
mysz | piszczy | - | 4 | Mysz je ziarno.
słoń | trąbi | słoniątko | 4 | Słoń je trawę, liście i owoce.
pająk | - | - | 8 | Pająk je głównie owady.
mucha | bzyczy | - | 6 | -
mrówka | - | - | 6 | -
królik | - | - | 4 | Królik je trawę, siano i warzywa.
bocian | klekocze | - | 2 | Bocian je żaby, myszy i owady.
"""

# nominative | locative | instrumental (after "po" and "przed")
_DAYS = """
poniedziałek|poniedziałku|poniedziałkiem;wtorek|wtorku|wtorkiem;środa|środzie|środą;czwartek|czwartku|czwartkiem;piątek|piątku|piątkiem;sobota|sobocie|sobotą;niedziela|niedzieli|niedzielą
"""
_MONTHS = """
styczeń|styczniu|styczniem;luty|lutym|lutym;marzec|marcu|marcem;kwiecień|kwietniu|kwietniem;maj|maju|majem;czerwiec|czerwcu|czerwcem;lipiec|lipcu|lipcem;sierpień|sierpniu|sierpniem;wrzesień|wrześniu|wrześniem;październik|październiku|październikiem;listopad|listopadzie|listopadem;grudzień|grudniu|grudniem
"""
_MONTH_LENGTHS = (31, 0, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
_ORDINALS = ("pierwszy", "drugi", "trzeci", "czwarty", "piąty", "szósty", "siódmy",
             "ósmy", "dziewiąty", "dziesiąty", "jedenasty", "dwunasty")

# Wordings of one question | ...
# The answer.
_FACTS = """
ile dni ma tydzień? | ile dni jest w tygodniu? | ile jest dni w tygodniu? | z ilu dni składa się tydzień?
Tydzień ma 7 dni.

ile miesięcy ma rok? | ile miesięcy jest w roku? | ile jest miesięcy w roku? | z ilu miesięcy składa się rok?
Rok ma 12 miesięcy.

ile dni ma rok? | ile dni jest w roku? | ile jest dni w roku? | ile dni trwa rok?
Rok ma 365 dni, a przestępny 366.

ile godzin ma doba? | ile godzin jest w dobie? | ile godzin ma dzień? | ile trwa doba?
Doba ma 24 godziny.

ile minut ma godzina? | ile minut jest w godzinie? | ile jest minut w godzinie? | ile minut trwa godzina?
Godzina ma 60 minut.

ile sekund ma minuta? | ile sekund jest w minucie? | ile jest sekund w minucie?
Minuta ma 60 sekund.

ile lat ma wiek? | ile lat trwa wiek? | ile lat to jeden wiek?
Wiek ma 100 lat.

jakie są pory roku? | wymień pory roku | podaj pory roku | ile jest pór roku?
Są cztery pory roku: wiosna, lato, jesień i zima.

kiedy pada śnieg? | o jakiej porze roku pada śnieg? | w której porze roku jest śnieg? | kiedy jest najzimniej?
Śnieg pada zimą.

kiedy jest najcieplej? | która pora roku jest najcieplejsza? | jaka jest najcieplejsza pora roku?
Najcieplej jest latem.

kiedy spadają liście? | o jakiej porze roku liście spadają z drzew? | w jakiej porze roku opadają liście?
Liście spadają jesienią.

kiedy jest boże narodzenie? | kiedy są święta bożego narodzenia? | kiedy obchodzimy boże narodzenie?
Boże Narodzenie jest 25 grudnia.

kiedy jest wigilia? | którego dnia jest wigilia? | kiedy obchodzimy wigilię?
Wigilia jest 24 grudnia.

kiedy jest sylwester? | którego jest sylwester? | kiedy obchodzimy sylwestra?
Sylwester jest 31 grudnia.

kiedy jest święto niepodległości polski? | kiedy jest dzień niepodległości? | kiedy polska świętuje niepodległość?
Święto Niepodległości jest 11 listopada.

kiedy jest święto konstytucji 3 maja? | co świętujemy 3 maja? | jakie święto jest 3 maja?
3 maja świętujemy uchwalenie Konstytucji 3 maja.

jaki kolor ma niebo? | jakiego koloru jest niebo? | jaki jest kolor nieba? | jakie jest niebo?
Niebo jest niebieskie.

jaki kolor ma trawa? | jakiego koloru jest trawa? | jaki jest kolor trawy? | jaka jest trawa?
Trawa jest zielona.

jaki kolor ma śnieg? | jakiego koloru jest śnieg? | jaki jest kolor śniegu? | jaki jest śnieg?
Śnieg jest biały.

jaki kolor ma słońce? | jakiego koloru jest słońce? | jaki jest kolor słońca?
Słońce widzimy jako żółte.

jaki kolor ma banan? | jakiego koloru jest banan? | jaki jest kolor banana?
Banan jest żółty.

jaki kolor ma pomidor? | jakiego koloru jest pomidor? | jaki jest kolor pomidora?
Pomidor jest czerwony.

jaki kolor ma ogórek? | jakiego koloru jest ogórek? | jaki jest kolor ogórka?
Ogórek jest zielony.

jaki kolor ma krew? | jakiego koloru jest krew? | jaki jest kolor krwi?
Krew jest czerwona.

jaki kolor ma węgiel? | jakiego koloru jest węgiel? | jaki jest kolor węgla?
Węgiel jest czarny.

jakie kolory ma flaga polski? | jak wygląda flaga polski? | jakiego koloru jest flaga polski? | jakie są barwy polski?
Flaga Polski jest biało-czerwona.

co jest godłem polski? | jakie jest godło polski? | jak wygląda godło polski?
Godłem Polski jest biały orzeł w koronie na czerwonym tle.

jaki jest hymn polski? | co jest hymnem polski? | jak nazywa się hymn polski?
Hymnem Polski jest „Mazurek Dąbrowskiego”.

jaka jest waluta polski? | jaka waluta jest w polsce? | czym się płaci w polsce? | jakie pieniądze są w polsce?
W Polsce płaci się złotymi.

jaka waluta jest w niemczech? | czym się płaci w niemczech? | jakie pieniądze są w niemczech?
W Niemczech płaci się w euro.

jaka waluta jest w usa? | czym się płaci w usa? | jakie pieniądze są w ameryce?
W USA płaci się dolarami.

jakie kraje graniczą z polską? | z kim graniczy polska? | wymień sąsiadów polski | jakich sąsiadów ma polska? | z jakimi państwami graniczy polska?
Polska graniczy z Niemcami, Czechami, Słowacją, Ukrainą, Białorusią, Litwą i Rosją.

ile województw ma polska? | ile jest województw w polsce? | na ile województw dzieli się polska?
Polska ma 16 województw.

ilu mieszkańców ma polska? | ile osób mieszka w polsce? | ile ludzi żyje w polsce? | ilu jest polaków?
W Polsce mieszka około 37 milionów osób.

jaka jest najdłuższa rzeka w polsce? | jak nazywa się najdłuższa rzeka polski? | która rzeka w polsce jest najdłuższa? | najdłuższa polska rzeka?
Najdłuższą rzeką w Polsce jest Wisła.

jaka jest najwyższa góra w polsce? | jaki jest najwyższy szczyt polski? | jak nazywa się najwyższy szczyt w polsce? | najwyższa góra polski?
Najwyższym szczytem w Polsce są Rysy.

jakie jest największe miasto w polsce? | które miasto w polsce jest największe? | największe miasto polski?
Największym miastem w Polsce jest Warszawa.

jakie jest największe jezioro w polsce? | które jezioro w polsce jest największe? | największe polskie jezioro?
Największym jeziorem w Polsce są Śniardwy.

nad jakim morzem leży polska? | jakie morze jest w polsce? | jakie morze ma polska?
Polska leży nad Morzem Bałtyckim.

jakie góry są w polsce? | wymień polskie góry | podaj góry w polsce | jakie są polskie góry?
W Polsce są na przykład Tatry, Beskidy, Bieszczady i Sudety.

jakie rzeki są w polsce? | wymień polskie rzeki | podaj trzy polskie rzeki | jakie są rzeki w polsce?
Polskie rzeki to na przykład Wisła, Odra i Warta.

jakie są duże miasta w polsce? | wymień miasta w polsce | podaj trzy polskie miasta | wymień polskie miasta
Duże miasta w Polsce to na przykład Warszawa, Kraków i Wrocław.

jaka była pierwsza stolica polski? | co było pierwszą stolicą polski? | które miasto było pierwszą stolicą polski?
Za pierwszą stolicę Polski uważa się Gniezno.

kiedy był chrzest polski? | w którym roku był chrzest polski? | kiedy polska przyjęła chrzest?
Chrzest Polski był w 966 roku.

kiedy była bitwa pod grunwaldem? | w którym roku była bitwa pod grunwaldem? | rok bitwy pod grunwaldem?
Bitwa pod Grunwaldem była w 1410 roku.

kiedy polska odzyskała niepodległość? | w którym roku polska odzyskała niepodległość? | kiedy polska stała się wolna?
Polska odzyskała niepodległość w 1918 roku.

kiedy polska weszła do unii europejskiej? | od kiedy polska jest w unii? | w którym roku polska wstąpiła do unii?
Polska weszła do Unii Europejskiej w 2004 roku.

kiedy wybuchła druga wojna światowa? | kiedy zaczęła się ii wojna światowa? | w którym roku zaczęła się druga wojna światowa?
Druga wojna światowa wybuchła 1 września 1939 roku.

kiedy skończyła się druga wojna światowa? | kiedy był koniec ii wojny światowej? | w którym roku skończyła się druga wojna światowa?
Druga wojna światowa skończyła się w 1945 roku.

kiedy wybuchła pierwsza wojna światowa? | kiedy zaczęła się i wojna światowa? | w którym roku zaczęła się pierwsza wojna światowa?
Pierwsza wojna światowa zaczęła się w 1914 roku.

kto był pierwszym królem polski? | jak nazywał się pierwszy król polski? | pierwszy król polski?
Pierwszym królem Polski był Bolesław Chrobry.

kto był pierwszym władcą polski? | jak nazywał się pierwszy władca polski?
Pierwszym historycznym władcą Polski był Mieszko I.

kto napisał pana tadeusza? | kto jest autorem pana tadeusza? | pan tadeusz kto napisał?
„Pana Tadeusza” napisał Adam Mickiewicz.

kto napisał lalkę? | kto jest autorem lalki? | lalka kto napisał?
„Lalkę” napisał Bolesław Prus.

kto napisał quo vadis? | kto jest autorem quo vadis?
„Quo vadis” napisał Henryk Sienkiewicz.

kto napisał romea i julię? | kto jest autorem romea i julii?
„Romea i Julię” napisał William Szekspir.

kto namalował mona lisę? | kto jest autorem mony lisy? | mona lisa kto namalował?
„Mona Lisę” namalował Leonardo da Vinci.

kto namalował bitwę pod grunwaldem? | kto jest autorem obrazu bitwa pod grunwaldem?
„Bitwę pod Grunwaldem” namalował Jan Matejko.

kto odkrył amerykę? | kto dopłynął do ameryki? | kiedy odkryto amerykę?
Krzysztof Kolumb dopłynął do Ameryki w 1492 roku.

kto pierwszy stanął na księżycu? | kto był pierwszym człowiekiem na księżycu? | kto pierwszy był na księżycu?
Pierwszym człowiekiem na Księżycu był Neil Armstrong.

kto był pierwszy w kosmosie? | kto był pierwszym człowiekiem w kosmosie? | kto pierwszy poleciał w kosmos?
Pierwszym człowiekiem w kosmosie był Jurij Gagarin.

kto odkrył polon i rad? | kto odkrył rad? | kto odkrył polon?
Polon i rad odkryli Maria Skłodowska-Curie i Piotr Curie.

kto wymyślił teorię względności? | kto stworzył teorię względności? | czyja jest teoria względności?
Teorię względności stworzył Albert Einstein.

na jakiej planecie żyjemy? | na jakiej planecie mieszkamy? | jak nazywa się nasza planeta? | jaka jest nasza planeta?
Żyjemy na planecie Ziemia.

ile planet jest w układzie słonecznym? | ile jest planet? | ile planet ma układ słoneczny?
W Układzie Słonecznym jest 8 planet.

jakie są planety? | wymień planety | wymień planety układu słonecznego | podaj nazwy planet
Merkury, Wenus, Ziemia, Mars, Jowisz, Saturn, Uran i Neptun.

jaka jest największa planeta? | która planeta jest największa? | największa planeta układu słonecznego?
Największą planetą Układu Słonecznego jest Jowisz.

jaka jest najmniejsza planeta? | która planeta jest najmniejsza? | najmniejsza planeta układu słonecznego?
Najmniejszą planetą Układu Słonecznego jest Merkury.

która planeta jest najbliżej słońca? | jaka planeta leży najbliżej słońca?
Najbliżej Słońca jest Merkury.

która planeta jest czerwona? | jaka jest czerwona planeta? | którą planetę nazywamy czerwoną?
Czerwoną planetą nazywamy Marsa.

która planeta ma pierścienie? | jaka planeta ma duże pierścienie?
Największe pierścienie ma Saturn.

co świeci w dzień? | co świeci na niebie za dnia? | co daje nam światło w dzień? | co widać na niebie w dzień?
W dzień świeci Słońce.

co świeci w nocy? | co widać na niebie w nocy? | co świeci na niebie nocą?
W nocy na niebie widać Księżyc i gwiazdy.

czym jest słońce? | co to jest słońce? | słońce to co?
Słońce to gwiazda, wokół której krąży Ziemia.

czym jest księżyc? | co to jest księżyc? | co krąży wokół ziemi?
Księżyc to naturalny satelita Ziemi.

wokół czego krąży ziemia? | co okrąża ziemia? | czy ziemia krąży wokół słońca?
Ziemia krąży wokół Słońca.

ile trwa obieg ziemi wokół słońca? | jak długo ziemia okrąża słońce? | w ile dni ziemia okrąża słońce?
Ziemia okrąża Słońce w około 365 dni.

czy ziemia jest płaska? | jaki kształt ma ziemia? | jakiego kształtu jest ziemia?
Ziemia jest prawie kulista.

ile jest kontynentów? | ile kontynentów jest na ziemi? | ile kontynentów ma ziemia?
Jest 7 kontynentów.

jakie są kontynenty? | wymień kontynenty | podaj nazwy kontynentów
Europa, Azja, Afryka, Ameryka Północna, Ameryka Południowa, Australia i Antarktyda.

jaki jest największy kontynent? | który kontynent jest największy? | największy kontynent?
Największym kontynentem jest Azja.

jaki jest najmniejszy kontynent? | który kontynent jest najmniejszy? | najmniejszy kontynent?
Najmniejszym kontynentem jest Australia.

na jakim kontynencie mieszkamy? | na jakim kontynencie żyją polacy?
Polska leży w Europie.

jaki jest największy ocean? | który ocean jest największy? | największy ocean?
Największym oceanem jest Ocean Spokojny.

jakie są oceany? | wymień oceany | podaj nazwy oceanów
Spokojny, Atlantycki, Indyjski, Południowy i Arktyczny.

jakie jest największe państwo? | jaki jest największy kraj na świecie? | który kraj jest największy?
Największym państwem świata jest Rosja.

jakie jest najmniejsze państwo? | jaki jest najmniejszy kraj na świecie? | który kraj jest najmniejszy?
Najmniejszym państwem świata jest Watykan.

jaka jest najwyższa góra? | jaka jest najwyższa góra na świecie? | który szczyt jest najwyższy na świecie?
Najwyższą górą świata jest Mount Everest.

jaka jest najdłuższa rzeka na świecie? | która rzeka jest najdłuższa na świecie?
Za najdłuższą rzekę świata zwykle uważa się Nil.

jaka jest największa pustynia? | jaka jest największa gorąca pustynia? | która pustynia jest największa?
Największą gorącą pustynią jest Sahara.

gdzie jest najzimniej? | gdzie jest najzimniej na ziemi? | jakie miejsce jest najzimniejsze?
Najzimniej jest na Antarktydzie.

gdzie żyją pingwiny? | gdzie mieszkają pingwiny? | gdzie można spotkać pingwiny?
Pingwiny żyją na półkuli południowej, między innymi na Antarktydzie.

gdzie żyją niedźwiedzie polarne? | gdzie mieszka niedźwiedź polarny?
Niedźwiedzie polarne żyją w Arktyce.

gdzie żyją kangury? | gdzie mieszkają kangury? | skąd są kangury?
Kangury żyją w Australii.

gdzie żyją lwy? | gdzie mieszkają lwy? | gdzie można spotkać lwa?
Lwy żyją głównie w Afryce.

gdzie żyją ryby? | gdzie mieszkają ryby? | gdzie pływają ryby?
Ryby żyją w wodzie.

gdzie mieszkają pszczoły? | gdzie żyją pszczoły? | jak nazywa się dom pszczół?
Pszczoły mieszkają w ulach.

co robią pszczoły? | co dają pszczoły? | co produkują pszczoły?
Pszczoły robią miód.

co daje krowa? | jakie zwierzę daje nam mleko? | skąd się bierze mleko? | od kogo jest mleko?
Mleko daje krowa.

co daje owca? | skąd się bierze wełna? | jakie zwierzę daje wełnę?
Owca daje wełnę.

co znosi kura? | skąd się biorą jajka? | jakie zwierzę znosi jajka?
Kura znosi jajka.

jakie zwierzę jest największe? | jakie jest największe zwierzę? | największe zwierzę świata?
Największym zwierzęciem jest płetwal błękitny.

jakie jest największe zwierzę na lądzie? | największe zwierzę lądowe?
Największym zwierzęciem lądowym jest słoń.

jakie zwierzę jest najszybsze? | jakie jest najszybsze zwierzę na lądzie? | które zwierzę biega najszybciej?
Najszybszym zwierzęciem lądowym jest gepard.

jakie zwierzę jest najwyższe? | jakie jest najwyższe zwierzę? | które zwierzę ma długą szyję?
Najwyższym zwierzęciem jest żyrafa.

jakie zwierzę ma trąbę? | kto ma trąbę? | które zwierzę ma długą trąbę?
Trąbę ma słoń.

jakie zwierzę ma paski? | które zwierzę jest w czarno-białe paski?
Czarno-białe paski ma zebra.

czy pies to zwierzę? | czym jest pies? | co to jest pies?
Pies to zwierzę domowe, przyjaciel człowieka.

czym jest kot? | co to jest kot? | czy kot to zwierzę?
Kot to zwierzę domowe, które łapie myszy.

czy wieloryb to ryba? | czy wieloryb jest rybą? | czym jest wieloryb?
Wieloryb to ssak, a nie ryba.

czy delfin to ryba? | czy delfin jest rybą? | czym jest delfin?
Delfin to ssak, a nie ryba.

czy ryby oddychają? | jak oddychają ryby? | czym oddychają ryby?
Ryby oddychają skrzelami.

czym oddycha człowiek? | czym oddychają ludzie? | jak oddycha człowiek?
Człowiek oddycha płucami.

ile palców ma człowiek? | ile mamy palców? | ile palców mają ludzie?
Człowiek ma 10 palców u rąk i 10 u nóg.

ile palców ma ręka? | ile palców jest u jednej ręki?
Jedna ręka ma 5 palców.

ile zębów ma człowiek? | ile mamy zębów? | ile zębów ma dorosły?
Dorosły człowiek ma zwykle 32 zęby.

ile oczu ma człowiek? | ile mamy oczu?
Człowiek ma dwoje oczu.

ile nóg ma człowiek? | ile mamy nóg?
Człowiek ma dwie nogi.

ile kości ma człowiek? | ile kości ma dorosły człowiek?
Dorosły człowiek ma około 206 kości.

co pompuje krew? | jaki organ pompuje krew? | do czego służy serce?
Serce pompuje krew w ciele.

do czego służy mózg? | czym myśli człowiek? | co robi mózg?
Mózg służy do myślenia i kieruje całym ciałem.

do czego służą oczy? | czym widzimy? | czym patrzymy?
Oczy służą do patrzenia.

do czego służą uszy? | czym słyszymy? | czym słuchamy?
Uszy służą do słuchania.

do czego służy nos? | czym wąchamy? | czym czujemy zapach?
Nosem wąchamy i oddychamy.

jakie są zmysły? | wymień zmysły | ile zmysłów ma człowiek?
Pięć podstawowych zmysłów to wzrok, słuch, węch, smak i dotyk.

w ilu stopniach wrze woda? | w jakiej temperaturze gotuje się woda? | kiedy woda wrze? | ile stopni ma wrząca woda?
Woda wrze w 100 stopniach Celsjusza.

w ilu stopniach zamarza woda? | w jakiej temperaturze zamarza woda? | kiedy woda zamarza?
Woda zamarza w 0 stopni Celsjusza.

co to jest lód? | czym jest lód? | z czego jest lód?
Lód to zamarznięta woda.

jaki jest wzór wody? | jaki wzór ma woda? | wzór chemiczny wody? | z czego składa się woda?
Wzór wody to H2O, czyli wodór i tlen.

czym oddychamy? | jaki gaz jest potrzebny do oddychania? | jakim gazem oddychają ludzie?
Do oddychania potrzebujemy tlenu.

z czego robi się chleb? | z czego jest chleb? | jak powstaje chleb?
Chleb robi się z mąki, wody i drożdży.

z czego robi się ser? | z czego jest ser? | z czego powstaje ser?
Ser robi się z mleka.

z czego robi się frytki? | z czego są frytki?
Frytki robi się z ziemniaków.

z czego robi się czekoladę? | z czego jest czekolada?
Czekoladę robi się z kakao.

z czego robi się papier? | z czego jest papier?
Papier robi się z drewna.

z czego robi się szkło? | z czego jest szkło?
Szkło robi się głównie z piasku.

z czego robi się masło? | z czego jest masło?
Masło robi się ze śmietany.

czy pomidor to owoc? | czy pomidor to warzywo?
Botanicznie pomidor to owoc, ale w kuchni traktujemy go jak warzywo.

czy banan to owoc? | czym jest banan? | co to jest banan?
Banan to żółty owoc.

czym jest marchewka? | co to jest marchewka? | czy marchewka to owoc?
Marchewka to warzywo.

co rośnie na jabłoni? | gdzie rosną jabłka? | na czym rosną jabłka?
Jabłka rosną na jabłoniach.

co jest potrzebne roślinom? | czego potrzebują rośliny? | czego potrzebuje kwiat żeby rosnąć?
Rośliny potrzebują wody, światła i powietrza.

skąd się bierze deszcz? | dlaczego pada deszcz? | jak powstaje deszcz?
Deszcz powstaje, gdy krople wody w chmurach robią się za ciężkie.

skąd się bierze tęcza? | jak powstaje tęcza? | kiedy jest tęcza?
Tęcza powstaje, gdy słońce świeci na krople deszczu.

dlaczego niebo jest niebieskie? | czemu niebo jest niebieskie?
Bo powietrze najmocniej rozprasza niebieskie światło.

dlaczego jest noc? | skąd się bierze noc? | dlaczego w nocy jest ciemno?
Bo Ziemia się obraca i nasza strona jest wtedy odwrócona od Słońca.

co to jest europa? | czym jest europa? | gdzie leży europa?
Europa to kontynent, na którym leży Polska.

co to jest polska? | czym jest polska? | co wiesz o polsce? | opowiedz o polsce | powiedz coś o polsce
Polska to państwo w Europie Środkowej. Jej stolicą jest Warszawa.

co to jest unia europejska? | czym jest unia europejska? | co to jest ue?
Unia Europejska to związek państw europejskich.

co to jest internet? | czym jest internet? | do czego służy internet?
Internet to sieć łącząca komputery na całym świecie.

co to jest komputer? | czym jest komputer? | do czego służy komputer?
Komputer to urządzenie, które liczy i przetwarza dane.

co to jest python? | czym jest python? | do czego służy python?
Python to popularny język programowania.

co to jest sztuczna inteligencja? | czym jest sztuczna inteligencja? | co to jest ai?
Sztuczna inteligencja to programy, które uczą się i rozwiązują zadania.

co to jest telefon? | do czego służy telefon?
Telefon służy do rozmów i wysyłania wiadomości.

do czego służy nóż? | do czego jest nóż? | czym kroimy chleb?
Nóż służy do krojenia.

do czego służy łyżka? | czym jemy zupę? | do czego jest łyżka?
Łyżką jemy zupę.

do czego służy parasol? | co chroni przed deszczem? | do czego jest parasol?
Parasol chroni przed deszczem.

do czego służy lodówka? | gdzie trzymamy jedzenie? | do czego jest lodówka?
Lodówka służy do przechowywania jedzenia w chłodzie.

do czego służy zegar? | co pokazuje zegar? | do czego jest zegarek?
Zegar pokazuje godzinę.

gdzie się leczy ludzi? | gdzie pracuje lekarz? | gdzie idzie chory?
Lekarz leczy ludzi w przychodni lub w szpitalu.

kto leczy ludzi? | kim jest lekarz? | co robi lekarz?
Lekarz leczy ludzi.

kto leczy zwierzęta? | kim jest weterynarz? | co robi weterynarz?
Weterynarz leczy zwierzęta.

kto gasi pożary? | kim jest strażak? | co robi strażak?
Strażak gasi pożary.

kto uczy w szkole? | kim jest nauczyciel? | co robi nauczyciel?
Nauczyciel uczy dzieci w szkole.

kto piecze chleb? | kim jest piekarz? | co robi piekarz?
Piekarz piecze chleb.

kto gotuje w restauracji? | kim jest kucharz? | co robi kucharz?
Kucharz gotuje jedzenie.

jaki jest numer alarmowy? | pod jaki numer dzwonić w razie wypadku? | jaki numer na pogotowie? | gdzie dzwonić po pomoc?
Numer alarmowy to 112.

ile liter ma polski alfabet? | ile liter jest w alfabecie? | ile jest liter w polskim alfabecie?
Polski alfabet ma 32 litery.

jaka jest pierwsza litera alfabetu? | od jakiej litery zaczyna się alfabet?
Pierwszą literą alfabetu jest A.

ile boków ma kwadrat? | ile kątów ma kwadrat? | co to jest kwadrat?
Kwadrat ma cztery równe boki i cztery kąty proste.

ile boków ma trójkąt? | ile kątów ma trójkąt? | co to jest trójkąt?
Trójkąt ma trzy boki i trzy kąty.

ile centymetrów ma metr? | ile cm ma metr? | ile to metr w centymetrach?
Metr ma 100 centymetrów.

ile metrów ma kilometr? | ile to kilometr? | ile m ma kilometr?
Kilometr ma 1000 metrów.

ile gramów ma kilogram? | ile g ma kilogram? | ile to kilogram w gramach?
Kilogram ma 1000 gramów.

ile groszy ma złoty? | ile groszy jest w złotówce? | ile groszy ma złotówka?
Złoty ma 100 groszy.

ile to tuzin? | ile sztuk ma tuzin?
Tuzin to 12 sztuk.

ilu graczy ma drużyna piłkarska? | ilu piłkarzy jest w drużynie? | ile osób gra w drużynie piłkarskiej?
Drużyna piłkarska ma na boisku 11 graczy.

ile trwa mecz piłki nożnej? | jak długo trwa mecz? | ile minut ma mecz piłkarski?
Mecz piłki nożnej trwa 90 minut.

wymień kolory | podaj trzy kolory | jakie znasz kolory? | powiedz trzy kolory
Czerwony, niebieski i zielony.

wymień owoce | podaj trzy owoce | jakie znasz owoce? | wymień trzy owoce | powiedz jakieś owoce
Jabłko, banan i gruszka.

wymień warzywa | podaj trzy warzywa | jakie znasz warzywa? | wymień trzy warzywa
Marchewka, pomidor i ogórek.

wymień zwierzęta | podaj trzy zwierzęta | jakie znasz zwierzęta? | wymień trzy zwierzęta
Pies, kot i koń.

jakie są zwierzęta domowe? | podaj zwierzęta domowe | podaj trzy zwierzęta domowe
Pies, kot i chomik.

wymień dzikie zwierzęta | podaj trzy dzikie zwierzęta | jakie zwierzęta żyją w lesie?
Wilk, lis i sarna.

wymień ptaki | podaj trzy ptaki | jakie znasz ptaki?
Wróbel, gołąb i bocian.

wymień drzewa | podaj trzy drzewa | jakie znasz drzewa?
Dąb, sosna i brzoza.

wymień kwiaty | podaj trzy kwiaty | jakie znasz kwiaty?
Róża, tulipan i stokrotka.

wymień sporty | podaj trzy sporty | jakie znasz sporty?
Piłka nożna, siatkówka i pływanie.

wymień zawody | podaj trzy zawody | jakie znasz zawody?
Lekarz, nauczyciel i strażak.

wymień pojazdy | podaj trzy pojazdy | jakie znasz pojazdy?
Samochód, autobus i rower.

wymień instrumenty | podaj trzy instrumenty | jakie znasz instrumenty?
Gitara, pianino i skrzypce.

wymień ubrania | podaj trzy ubrania | jakie znasz ubrania?
Koszulka, spodnie i kurtka.

wymień meble | podaj trzy meble | jakie znasz meble?
Stół, krzesło i szafa.

wymień państwa | podaj trzy państwa | podaj trzy kraje | jakie znasz kraje?
Polska, Niemcy i Francja.

wymień stolice | podaj trzy stolice | jakie znasz stolice?
Warszawa, Berlin i Paryż.

wymień dni tygodnia | podaj dni tygodnia | jakie są dni tygodnia?
Poniedziałek, wtorek, środa, czwartek, piątek, sobota i niedziela.

wymień miesiące | podaj miesiące | jakie są miesiące?
Styczeń, luty, marzec, kwiecień, maj, czerwiec, lipiec, sierpień, wrzesień, październik, listopad i grudzień.

jaki jest pierwszy dzień tygodnia? | od jakiego dnia zaczyna się tydzień? | którego dnia zaczyna się tydzień?
Pierwszym dniem tygodnia jest poniedziałek.

jaki jest ostatni dzień tygodnia? | jakim dniem kończy się tydzień?
Ostatnim dniem tygodnia jest niedziela.

kiedy jest weekend? | jakie dni to weekend? | co to jest weekend?
Weekend to sobota i niedziela.
"""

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
    for name, of, capital, where, language in _lines(_COUNTRIES):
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
                   f"podaj język urzędowy {of}"], answer
    yield ["stolicą jakiego kraju jest Waszyngton?",
           "Waszyngton to stolica czego?"], "Waszyngton to stolica Stanów Zjednoczonych."


def _places_and_people():
    for place, answer in _lines(_PLACES):
        lies = "leżą" if " leżą " in answer else "leży"
        is_ = "są" if lies == "leżą" else "jest"
        yield [f"gdzie {lies} {place}?", f"gdzie {is_} {place}?",
               f"gdzie znajduj{'ą' if is_ == 'są' else 'e'} się {place}?"], answer
    for person, answer in _lines(_PEOPLE):
        verb = "była" if " była " in answer else "był"
        yield [f"kim {verb} {person}?", f"kto to {verb} {person}?", f"kim jest {person}?",
               f"{person} kto to?", f"co wiesz o osobie {person}?"], answer


def _language():
    for polish, english in _items(_WORDS):
        yield [f"jak jest po angielsku '{polish}'?", f"jak jest {polish} po angielsku?",
               f"przetłumacz '{polish}' na angielski", f"{polish} po angielsku",
               f"jak powiedzieć {polish} po angielsku?"], f"{_first_upper(english)}."
        yield [f"co znaczy '{english}'?", f"co znaczy {english} po polsku?",
               f"przetłumacz '{english}'", f"{english} po polsku",
               f"jak po polsku jest '{english}'?"], f"{_first_upper(polish)}."
    for pair in _items(_OPPOSITES):
        for word, opposite in (pair, pair[::-1]):
            yield [f"jakie jest przeciwieństwo słowa '{word}'?", f"przeciwieństwo {word}",
                   f"co jest przeciwieństwem słowa {word}?",
                   f"jaki wyraz jest przeciwny do '{word}'?"], f"{_first_upper(opposite)}."


def _animals():
    by_sound = {}
    for name, sound, young, legs, food in _lines(_ANIMALS):
        big = _first_upper(name)
        if sound != "-":
            by_sound.setdefault(sound, []).append(big)
            yield [f"co robi {name}?", f"jak robi {name}?", f"jaki dźwięk wydaje {name}?"
                   ], f"{big} {sound}."
        if young != "-":
            yield [f"jak nazywa się młode zwierzęcia {name}?", f"jak nazywa się małe zwierzę, gdy dorosłe to {name}?"
                   ], f"Młode nazywa się {young}."
        noun = "nogi" if legs in "24" else "nóg"
        yield [f"ile nóg ma {name}?", f"ile {name} ma nóg?", f"ile łap ma {name}?"
               ], f"{big} ma {legs} {noun}."
        if food != "-":
            yield [f"co je {name}?", f"czym się żywi {name}?", f"co lubi jeść {name}?"], food
    for sound, names in by_sound.items():
        if len(names) == 1:
            yield [f"kto {sound}?", f"które zwierzę {sound}?", f"co to za zwierzę, które {sound}?"
                   ], f"{names[0]} {sound}."


def _calendar():
    for items, word, what in ((_items(_DAYS), "dzień", "dniu"),
                              (_items(_MONTHS), "miesiąc", "miesiącu")):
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
    for group in _FACTS.strip().split("\n\n"):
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
