# MiniGPT

MiniGPT to edukacyjny model językowy GPT napisany od podstaw. Projekt zawiera własny autograd, transformer, tokenizer BPE, optymalizator AdamW, trening na CPU przez NumPy oraz opcjonalne obliczenia GPU przez CuPy.

Repozytorium zawiera kod i dane do fine-tuningu (`sft_data/`), ale nie zawiera modelu, checkpointów, wag ani korpusu pretrainingu. Plik `datasets/gollem-corpus-16b-pl_source.txt` jest krótką notatką o źródle i ustawieniach próbkowania, a nie zawartością datasetu. Do korzystania z CLI, API i MiniGPT Studio potrzebujesz własnego, kompatybilnego checkpointu MiniGPT. Projekt nie udostępnia linku ani automatycznego mechanizmu pobierania modelu.

## Wymagania

- Python 3.12 lub nowszy
- Node.js `22.22.2` lub nowszy w linii `22.x`, `24.15.0` lub nowszy w linii `24.x`, albo `26.0.0+`; wymagania wynikają z obecnego lockfile
- pnpm `11.25.0` (wersja przypięta w `frontend/package.json`)
- `datasets` tylko do treningu na datasetach Hugging Face
- CuPy zgodne z CUDA tylko wtedy, gdy chcesz używać GPU

## Instalacja po sklonowaniu (Windows PowerShell)

Sklonuj repozytorium i przejdź do jego katalogu:

```powershell
git clone https://github.com/debekami/MiniGPT.git
Set-Location .\MiniGPT
```

Utwórz środowisko Pythona i zainstaluj zależności backendu. Instalacja podstawowa zawiera NumPy, FastAPI i Uvicorn; nie pobiera modelu ani datasetu.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

Pakiety developerskie i `datasets` są opcjonalne. Jeśli potrzebujesz narzędzi developerskich oraz pobierania danych treningowych z Hugging Face, zainstaluj dodatki projektu poleceniem `python -m pip install -e ".[dev,corpus]"`.

Do samych testów backendu zainstaluj tylko dodatki developerskie, bez zależności do datasetów:

```powershell
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v
```

CuPy nie jest instalowane automatycznie, ponieważ wymagany pakiet zależy od wersji CUDA. Doinstaluj wariant zgodny ze środowiskiem, a potem sprawdź, czy GPU jest widoczne:

```powershell
python -c "import cupy as cp; print(cp.cuda.runtime.getDeviceCount())"
```

Trening w `train_model.py` domyślnie używa GPU. Jeśli chcesz trenować na CPU, ustaw `USE_GPU = False` w tym pliku. CLI generuje na CPU domyślnie i działa bez CuPy/CUDA; urządzenie można wybrać opcją `--device`. Aby generować na GPU, zainstaluj wariant CuPy zgodny z CUDA i uruchom CLI z `--device gpu`.

### Wymagany checkpoint

Przed uruchomieniem API lub CLI przygotuj własny checkpoint zgodny z MiniGPT. Wskaż katalog zawierający co najmniej `config.json`, `tokenizer.json` i `weights.npz`; loader obsługuje tokenizery znakowe i BPE. Samo sklonowanie repozytorium nie tworzy ani nie pobiera checkpointu. Nie ma w projekcie linku do gotowych wag.

## Trening

Ustawienia w `train_model.py` są obecnie przygotowane pod Kaggle (m.in. ścieżki `/kaggle/working/...` i domyślny GPU). Poniższe polecenia nie są instrukcją treningu na świeżym Windowsie. Do uruchomienia gotowego API/CLI użyj własnego checkpointu zgodnie z sekcją [Wymagany checkpoint](#wymagany-checkpoint); repozytorium nie zawiera wag ani danych.

### Kalkulator

Model nie musi liczyć „w głowie”. Gdy odpowiada na działanie, zapisuje je w wywołaniu kalkulatora i zatrzymuje się na znaku `=`: `<<298 + 55=`. Generator (`minigpt.tools.calculator`) liczy wynik i dopisuje go za model (`353>>`), a model przepisuje go do zdania: `<<298 + 55=353>>298 + 55 = 353.`. Wywołanie jest ukryte — użytkownik widzi tylko `298 + 55 = 353.`. Kalkulator zna `+ - * / :` i nawiasy; tekst jest parsowany, nigdy wykonywany jako kod.

W fine-tuningu (`FINETUNE_CALCULATOR = True`) każde poprawne działanie w odpowiedziach dostaje takie wywołanie, a wynik wpisany przez kalkulator nie jest celem treningu — model nie uczy się go zgadywać. Przy generowaniu kalkulator jest domyślnie włączony (`GenerationConfig.calculator`); modele trenowane bez niego po prostu go nie wywołują. Ocena wypisuje, w ilu odpowiedziach model go użył.

### Data i godzina

Tak samo jak kalkulator działa zegar (`minigpt.tools.clock`). Model pyta go o `godzina`, `data`, `dzień`, `miesiąc` albo `rok`, np. `<<godzina=` → generator dopisuje `14:36>>`, a model przepisuje wynik: `<<godzina=14:36>>Jest 14:36.`. Kilka wywołań może iść jedno po drugim: `<<dzień=piątek>><<data=11 grudnia 2026>>Dziś jest piątek, 11 grudnia 2026.`. Czas pochodzi z komputera, na którym działa model; zmienna `MINIGPT_TIMEZONE` (np. `Europe/Warsaw`) wymusza strefę (na Windows potrzebny jest wtedy pakiet `tzdata`).

Pytania do fine-tuningu leżą w `sft_data/zegar/pytania.txt`: bloki jak w `sytuacje/`, a w odpowiedziach `{godzina}`, `{data}`, `{dzień}`, `{miesiąc}`, `{rok}`. Każde pytanie trafia do treningu `FINETUNE_CLOCK_REPEATS` razy, za każdym razem z inną losową chwilą, więc model uczy się przepisywać wynik zegara, a nie zapamiętywać jedną godzinę. Część sformułowań jest odłożona do walidacji. Zegar działa tylko z `FINETUNE_CALCULATOR = True` (ten sam mechanizm narzędzi). Model wytrenowany przed tą zmianą zegara nie wywoła — trzeba powtórzyć fine-tuning.

### Kilka kart graficznych

`NUM_GPUS` w `train_model.py` (albo opcja `--gpus N`) ustala, na ilu kartach trenuje model. Domyślnie `2`, pod Kaggle z akceleratorem **GPU T4 x2**. Każda karta trzyma kopię modelu i liczy własne `BATCH_SIZE` przykładów (w SFT `FINETUNE_BATCH_SIZE`); karta 0 uśrednia gradienty, robi krok optymalizatora i kopiuje nowe wagi na pozostałe karty. Krok jest więc taki sam, jak na jednej karcie z batchem `NUM_GPUS` razy większym — dlatego epoka ma tyle razy mniej kroków. Walidacja, ocena i zapis checkpointów działają na karcie 0, a checkpointy mają ten sam format co przy jednej karcie.

`--gpus 1` przywraca dotychczasowy trening na jednej karcie. Przy `USE_GPU = False` `NUM_GPUS` jest pomijane. Zmiana liczby kart przy wznawianiu przerwanej epoki zaczyna tę epokę od początku, bo zmienia się podział na batche.

Na Kaggle z dwiema kartami można sprawdzić, że dwie karty liczą to samo co jedna: `!python -m pytest tests/test_data_parallel.py -q` (na komputerze bez dwóch GPU ten test jest pomijany).

### Architektura: RoPE, RMSNorm, SwiGLU; mixed precision i akumulacja gradientów

Ustawienia w `train_model.py`:

- `POSITIONAL_ENCODING = "rope"` — pozycje tokenów jako obrót zapytań i kluczy w atencji (RoPE) zamiast tablicy pozycji. Iloczyn zapytania i klucza zależy wtedy tylko od odległości między tokenami, a model ma o `CONTEXT_LENGTH × EMBEDDING_DIM` parametrów mniej. Działa tylko w trybie `new`; `continue` i `finetune` biorą rodzaj pozycji z checkpointu, więc MiniGPTv1/v2 (`"learned"`) wczytują się bez zmian. Przy RoPE `extend_model_context` nie dokleja żadnych wag.
- `NORM = "rmsnorm"` — RMSNorm zamiast LayerNorm: dzieli wektor przez pierwiastek ze średniej kwadratów i mnoży przez wagę, bez odejmowania średniej i bez przesunięcia (beta). Mniej obliczeń, a jakość zwykle ta sama (LLaMA, Mistral). Liczona zawsze w float32.
- `FEED_FORWARD = "swiglu"` — warstwa MLP z bramką: `fc2(silu(x·W_bramki) * (x·W_góry))`. Ma trzy macierze zamiast dwóch, więc ukryta szerokość to 2/3 szerokości GELU zaokrąglone do wielokrotności 64 (dla 512: 1408); wag jest mniej więcej tyle samo. Obie macierze wejściowe to jeden `Linear` dwa razy szerszy, czyli jedno mnożenie macierzy.
- `NORM` i `FEED_FORWARD`, tak jak `POSITIONAL_ENCODING`, dotyczą tylko trybu `new`; checkpoint zapisuje je w `config.json`, a stare checkpointy (bez tych pól) wczytują się jako `layernorm` + `gelu`.
- `MIXED_PRECISION = True` — mnożenia macierzy w float16, co na T4 uruchamia rdzenie tensorowe. Wagi, które aktualizuje AdamW, strumień rezydualny, LayerNorm, softmax i loss zostają w float32. Gradienty są przed backwardem mnożone przez skalę loss (start 65 536), żeby małe wartości nie zaokrąglały się w float16 do zera. Jeśli któryś gradient przekroczy zakres, krok jest pomijany, a skala maleje o połowę; po 2000 udanych krokach rośnie dwukrotnie. Log pokazuje `skala …` i ewentualnie `(pominięte kroki: N)`. Kilka pominiętych kroków na starcie jest normalne. Skala zapisuje się w checkpoincie do wznowienia. Przy `USE_GPU = False` ustawienie jest ignorowane.
- `GRAD_ACCUMULATION_STEPS` (w SFT `FINETUNE_GRAD_ACCUMULATION_STEPS`) — ile batchy składa się na jeden krok optymalizatora. Każdy token liczy się tak samo, więc krok jest identyczny z krokiem na batchu tyle razy większym, a pamięć zajmuje tyle co jeden batch. Przykładów na krok: `BATCH_SIZE × NUM_GPUS × GRAD_ACCUMULATION_STEPS`. Plan LR (rozgrzewka i cosinus) liczy kroki optymalizatora; `krok x/y` w logu liczy batche. Przy większym kroku zwykle można podnieść `LEARNING_RATE`.

### Pretraining od początku

```powershell
python train_model.py new
```

Aktualna konfiguracja to **MiniGPTv4**: 12 warstw o szerokości 512 (ok. 43 mln parametrów; v3: 8 warstw, 30 mln), słownik 8 192 tokenów (v2: 4 096), warstwa wyjściowa korzystająca z macierzy embeddingu (`TIE_EMBEDDINGS`), ok. 850 mln tokenów treningowych (v3: 600 mln, v2: 100 mln), dwie karty po 16 przykładów i `LEARNING_RATE = 0.0012` (v3: 0.0014). Na 2× T4 to ok. 14 h, czyli dwie sesje Kaggle (`new`, potem `continue`). Wynik trafia do `/kaggle/working/checkpoints/MiniGPTv4`, więc MiniGPTv3 zostaje nietknięty.

Korpus v4 jest przygotowywany inaczej niż v3: większy bufor tasowania strumienia (`GOLLEM_SHUFFLE_BUFFER = 10_000`, v3: 1 000), walidacja co 1000. dokument (`GOLLEM_VALIDATION_EVERY`), więc zbiera się z ok. 60% strumienia, a nie z jego pierwszych kilku milionów tokenów, i faza końcowa z co 10. dokumentu całego korpusu zamiast z jego końca. W v3 walidacja i faza końcowa pochodziły z różnych części strumienia, przez co loss walidacji rósł w fazie końcowej. Korpus v3 nie pasuje do tych ustawień: trzeba go przygotować od nowa (`prepare`).

Ustawienia treningu (od v3):

- **Bez dropoutu w pretrainingu** (`DROPOUT = 0.0`). Przy jednej epoce każdy fragment korpusu model widzi raz, więc nie ma czego wkuwać na pamięć. Fine-tuning, w którym dane się powtarzają, włącza dropout `FINETUNE_DROPOUT = 0.1`.
- **AdamW jak w LLM-ach:** `ADAM_BETA2 = 0.95` (zamiast 0.999: drugi moment szybciej reaguje na nagły skok gradientu, więc jest mniej skoków loss) i `WEIGHT_DECAY = 0.1`, tylko dla wag macierzy. Te same ustawienia dostaje `continue` (stan AdamW z checkpointu zostaje, zmieniają się tylko te dwie wartości) i `finetune`.
- **Mniejsze warstwy wyjściowe bloków:** wagi `projection` w atencji i `fc2` w MLP, które dopisują do strumienia rezydualnego, są przy tworzeniu modelu mnożone przez 1/√(2·`NUM_LAYERS`) (jak w GPT-2). Suma wkładów wszystkich bloków nie rośnie wtedy z głębokością. Dotyczy tylko nowych modeli; wczytane checkpointy mają swoje wagi.
- **Faza końcowa** (`FINAL_PHASE_FRACTION = 0.1`). 10% tokenów treningowych (co 10. dokument całego korpusu, `minigpt.data.anneal.split_final_documents`) idzie na koniec planu, czyli na końcówkę cosinusa, gdy LR jest już niski, model trenuje:
  - na **dłuższym kontekście** `FINAL_CONTEXT_LENGTH = 512` z batchem `FINAL_BATCH_SIZE = 8` na kartę (tyle samo tokenów na krok co 16 × 256). Z RoPE nie trzeba dokładać wag; model z tablicą pozycji zostaje przy swoim kontekście,
  - na **lepszych danych (annealing):** tych dokumentach, które przeszły prosty filtr jakości (co najmniej `ANNEAL_MIN_DOCUMENT_TOKENS` tokenów i udział różnych trójek tokenów co najmniej `ANNEAL_MIN_DISTINCT_TRIGRAMS`, co odrzuca spam, powtarzane menu i listy linków), oraz na **rozmowach i zadaniach z danych SFT** (`ANNEAL_DIALOGUE_SHARE = 0.1`). Do rozmów trafia tylko ich treningowa część, bez pytań z ewaluacji i walidacji, zapisana dokładnie tak jak w fine-tuningu. Filtr to heurystyka; prawdziwie wybrane teksty (np. encyklopedia) wymagałyby osobnego źródła.

  Obie fazy mają jeden plan LR. Log pokazuje, ile kroków przypada na fazę końcową. Po przerwaniu `continue` po liczbie kroków AdamW rozpoznaje, w której fazie był trening, i wznawia go w tym samym miejscu. Walidacja w fazie końcowej liczy się na kontekście 512, więc porównywanie zaczyna się od nowa, a za najlepszy model uchodzi najlepszy model fazy końcowej. Checkpoint ma wtedy `context_length = 512`, więc fine-tuning może używać dłuższych rozmów (`FINETUNE_CONTEXT_LENGTH`).

Dane najlepiej przygotować osobno, w sesji bez GPU (nie zużywa limitu GPU):

```powershell
python train_model.py prepare
```

Tryb `prepare` uczy tokenizer i zapisuje tokeny w `DATA_PATH` (`tokens.bin`, `tokenizer.json`, `meta.json`). Gotowy korpus z innej sesji wskazuje się opcją `--data`, np. `python train_model.py new --data /kaggle/input/...`; folder jest wtedy tylko czytany.

Domyślnie skrypt strumieniuje próbkę wyłącznie z konfiguracji `default` zbioru [SlayerLab/gollem-corpus-16b-pl](https://huggingface.co/datasets/SlayerLab/gollem-corpus-16b-pl). Limity próbki i pozostałe parametry są ustawione w sekcji konfiguracji `train_model.py`. Tryb `new` trenuje tokenizer BPE i rozpoczyna trening nowego modelu. Może to być długie, zwłaszcza przy pierwszym trenowaniu tokenizera.

### Kontynuowanie treningu

```powershell
python train_model.py continue
```

Tryb `continue` wczytuje checkpoint bazowy i stan optymalizatora, jeśli są dostępne. Wykorzystuje zapisany tokenizer oraz cache tokenów, gdy odpowiadają aktualnej próbce danych. Wartość `EPOCHS` oznacza liczbę epok wykonywanych w tym uruchomieniu.

### Fine-tuning instrukcyjny

```powershell
python train_model.py finetune
```

Wszystkie dane SFT pisane ręcznie leżą w repozytorium w folderze `sft_data/` (opis niżej), więc na Kaggle nie trzeba ich wgrywać osobno. Skrypt wczytuje model bazowy ze ścieżki `/kaggle/working/checkpoints/MiniGPTv4` (`CHECKPOINT_PATH`) i zapisuje wynik w `/kaggle/working/checkpoints/MiniGPTv4_SFT` (`FINETUNE_CHECKPOINT_PATH`). Żeby dostroić MiniGPTv3, zmień obie ścieżki na `MiniGPTv3` / `MiniGPTv3_SFT`. Są to ścieżki środowiska Kaggle; model bazowy trzeba przygotować osobno.

| Plik lub folder w `sft_data/` | Zawartość | Ustawienie |
| --- | --- | --- |
| `my_sft.jsonl` | rozmowy `{"prompt", "answer"}` | `FINETUNE_DATASET_ID`, `FINETUNE_CHAT_REPEATS` |
| `rozmowy/krotkie.txt` | krótkie wiadomości: „hej”, „ok”, „dzięki”, „pa” | zawsze |
| `rozmowy/odpowiedzi_na_odpowiedz.txt` | odpowiedzi na wypowiedź asystenta | `FINETUNE_MULTI_TURN` |
| `sytuacje/*.txt` | sytuacje (smutek, sukces, pytania o model…) w wielu sformułowaniach | `FINETUNE_INTENT_REPEATS` |
| `wiedza/*.txt` | kraje, miejsca, zwierzęta, słówka, fakty | `FINETUNE_KNOWLEDGE_REPEATS` |
| `zegar/pytania.txt` | pytania o datę i godzinę (wywołania zegara) | `FINETUNE_CLOCK_REPEATS` |
| `niewiem/pytania.txt` | pytania, na które model nie może znać odpowiedzi | `FINETUNE_UNKNOWN_EXAMPLES` |

Każdy plik zaczyna się komentarzem (`#`) z opisem formatu. Kod w `src/minigpt/data/` tylko zamienia te dane na przykłady treningowe: układa pytania o fakty z szablonów, dodaje warianty pisowni („czesc”, bez kropki) i rozmowy wieloturowe, a działania matematyczne (`FINETUNE_MATH_EXAMPLES`) generuje sam, bo wyniki muszą być policzone. Ustawienie `0` wyłącza dany rodzaj danych. W plikach sytuacji część sformułowań każdej sytuacji trafia tylko do walidacji, więc ocena epoki sprawdza, czy model rozumie sytuację, a nie tylko zapamiętane zdanie. Pytania z `evaluation/questions.jsonl` nigdy nie trafiają do treningu. Kod `InstructionDataset` przetwarza przykłady `user`/`assistant` i odrzuca te, które nie mieszczą się w kontekście. Po zakończeniu fine-tuningu skrypt uruchamia ocenę modelu na pytaniach z `evaluation/questions.jsonl`.

Co jeszcze robi fine-tuning:

- **Wszystkie odpowiedzi rozmowy wieloturowej są celami**, nie tylko ostatnia. Rozmowa ma wcześniejsze tury w polu `history` (`[wiadomość, odpowiedź, trenowana]`, zob. `minigpt.data.dialogue`). Dwa rodzaje wcześniejszych odpowiedzi są tylko kontekstem: wypowiedź z `odpowiedzi_na_odpowiedz.txt` doklejona w miejsce odpowiedzi (nie odpowiada na pytanie przed nią) i odpowiedź z działaniem, bo w historii nie ma wywołań kalkulatora, a model nie może się uczyć liczyć bez niego. `\n` po wcześniejszej odpowiedzi nie jest celem, bo odpowiedź kończy się tokenem EOS. Na danych z repozytorium to ok. 8 800 dodatkowych trenowanych odpowiedzi.
- **Odpowiedzi „nie wiem”** (`FINETUNE_UNKNOWN_EXAMPLES = 600`): pytania o zmyślone osoby, miejscowości i firmy (za każdym razem inne nazwy, nigdy ludzie ani miejsca z `wiedza/`), o zbyt szczegółowe fakty („ile kosztował chleb w Łodzi 8 sierpnia 1999 roku?”) i o życie użytkownika. Część szablonów trafia tylko do walidacji. Warto w ocenie sprawdzić, czy model nie zaczął odpowiadać „nie wiem” na pytania o rzeczy, które zna.
- **NEFTune** (`FINETUNE_NEFTUNE_ALPHA = 5.0`): w czasie treningu do embeddingów tokenów dochodzi losowy szum o skali alpha / √(długość · szerokość). Model nie może polegać na dokładnym wektorze zdania widzianego wiele razy, więc mniej wkuwa. W walidacji, ocenie i generacji szumu nie ma. W badaniach część poprawy brała się z dłuższych odpowiedzi; efekt najlepiej sprawdzić ewaluacją, a `0` go wyłącza.
- **Tekst z korpusu** (`FINETUNE_PRETRAIN_SHARE = 0.05`): 5% tokenów każdej epoki to losowe okna zwykłego tekstu z przygotowanego korpusu, trenowane na wszystkich tokenach jak w pretrainingu, żeby wąskie dane SFT nie zabierały modelowi języka. Korpus musi być w `DATA_PATH` (na Kaggle np. `--data /kaggle/input/...`) i pochodzić z tego samego tokenizera; jeśli go nie ma, skrypt wypisze ostrzeżenie i trenuje bez domieszki. Okna są losowane raz, te same w każdej epoce.
- **Dropout** `FINETUNE_DROPOUT = 0.1` (w pretrainingu 0).

### Tokeny ról

W MiniGPTv3 `<|user|>` i `<|assistant|>` to osobne tokeny, tak jak EOS (`ROLE_TOKENS = True`). Są dopisane za słownikiem BPE, a słownik dopełniają tokeny zapasowe do wielokrotności 8 (8192 → 8200; warstwa wyjściowa jest wtedy szybkim mnożeniem na rdzeniach tensorowych). Scalenia BPE się nie zmieniają, więc przygotowany korpus pasuje dalej. Model uczy się tych tokenów w rozmowach fazy końcowej pretrainingu i w SFT. Tekst wiadomości nigdy nie staje się tokenem roli: przed złożeniem promptu każde `<|` w wiadomości dostaje niewidoczny znak (`minigpt.tokenizer.special.escape_special`), więc wpisanie `<|assistant|>` w wiadomości nie podrobi tury. Generacja kończy się także wtedy, gdy model zacznie turę użytkownika. Checkpointy MiniGPTv1/v2 nie mają tych tokenów i czytają role jak zwykły tekst.

Opcja `--profile-batches` mierzy przygotowanie i czas `train_step` dla pierwszych batchy:

```powershell
python train_model.py new --profile-batches 8
```

## Generowanie tekstu

CLI domyślnie szuka checkpointu pod `checkpoints/MiniGPTv2_SFT`, ale katalog ten nie jest częścią repozytorium. Podaj ścieżkę do własnego checkpointu opcją `--checkpoint`:

```powershell
python -m minigpt --checkpoint "C:\pełna\ścieżka\do\własnego\checkpointu"
```

Przykład z krótszą generacją:

```powershell
python -m minigpt --checkpoint "C:\pełna\ścieżka\do\własnego\checkpointu" --device cpu --temperature 0.7 --max-new-tokens 48
```

Generowanie na CPU nie wymaga CuPy ani CUDA. Opcja `--device gpu` jawnie wybiera backend CuPy i wymaga dostępnego, zgodnego środowiska CUDA.

Przydatne opcje CLI:

- `--checkpoint` — katalog checkpointu
- `--device cpu|gpu` — urządzenie generowania; domyślnie `cpu`
- `--max-new-tokens` — limit generowanych tokenów
- `--temperature` — losowość generowania; `0` wybiera najbardziej prawdopodobny token
- `--top-k` — ogranicza losowanie do najbardziej prawdopodobnych tokenów
- `--top-p` — losowanie z najmniejszego zbioru najbardziej prawdopodobnych tokenów, których prawdopodobieństwa sumują się do co najmniej P (np. `0.9`); gdy model jest pewny, zostaje mało tokenów, gdy nie jest — więcej. Działa razem z `--top-k` i tylko przy `--temperature` większym od 0
- `--effort low|medium|high` — Best-of-N (opis niżej); domyślnie `low`
- `--effort-samples 1,4,16` — ile odpowiedzi losować dla low, medium i high

CLI przekazuje historię bieżącej sesji w promptach i usuwa najstarsze zakończone wymiany, gdy przekroczony jest limit kontekstu.

Modele z RoPE generują dowolnie długo przy jednym odczycie każdego tokenu: gdy rozmowa przekroczy kontekst, KV cache przesuwa okno — najstarsze tokeny wypadają, a nowe dopisują się do zapamiętanych kluczy. RoPE zależy tylko od odległości między tokenami, więc zapamiętane klucze nadal pasują. Modele z tablicą pozycji (MiniGPTv1/v2) po przekroczeniu kontekstu, tak jak wcześniej, czytają przy każdym tokenie całe okno od nowa.

### Best-of-N: `effort`

Parametr `effort` daje lepszą odpowiedź kosztem czasu, bez zmiany modelu. Działa tylko przy generowaniu (`minigpt.generation.best_of_n`):

| effort | odpowiedzi | czas |
| --- | --- | --- |
| `low` (domyślnie) | 1, dokładnie jak dotąd | ×1 |
| `medium` | 4 | ok. ×4 |
| `high` | 16 | ok. ×16 |

Przy `medium` i `high` model pisze N odpowiedzi i zwracana jest jedna z nich:

- **głosowanie większościowe (self-consistency)**, gdy co najmniej połowa odpowiedzi kończy się liczbą: wynikiem kalkulatora `<<12 + 7=19>>` albo zapisanym `= 19`. Wygrywa wynik, który padł najczęściej (5, 5.0 i 5,0 to jeden wynik). Przy remisie wygrywa grupa z najbardziej prawdopodobną odpowiedzią, a z grupy zwycięskiej — jej najbardziej prawdopodobna odpowiedź;
- **reranking prawdopodobieństwem** w pozostałych przypadkach: wygrywa odpowiedź o najwyższym średnim log-prawdopodobieństwie tokenów. Liczy się średnia, a nie suma, żeby krótka odpowiedź nie wygrywała tylko dlatego, że jest krótka. Tokeny wpisane przez kalkulator i zegar się nie liczą, token końca odpowiedzi tak.

Przy N > 1 temperatura 0 zamienia się na 0.7, bo inaczej wszystkie odpowiedzi byłyby identyczne. Każda odpowiedź korzysta z narzędzi (kalkulator, zegar) osobno. Liczbę odpowiedzi ustawia `--effort-samples` w CLI i ewaluacji oraz `MINIGPT_EFFORT_SAMPLES` w API. `generate(..., return_logprobs=True)` zwraca obok tekstu sumę i średnią log-prawdopodobieństw.

Na MiniGPTv2_SFT2 `medium` dał 130/202 wobec 129/202 dla `low` (ewaluacja z repozytorium, 4× dłużej). Błędy tego modelu przy dużych liczbach powtarzają się we wszystkich próbach, więc głosowanie nie ma czego poprawić. Best-of-N pomaga, gdy model *czasem* trafia, czyli gdy pierwsza próba bywa zła, a kolejne dobre.

Ewaluacja ocenia każdy poziom osobno, każdy z własnym raportem i własnymi wierszami w `history.csv`. `low` zapisuje się pod samą nazwą modelu, jak dotąd, a pozostałe poziomy jako `nazwa@medium` i `nazwa@high`. Dzięki temu porównanie v2 z v3 zawsze zestawia ten sam poziom. Losowanie startuje ze stałego ziarna (`--seed`), więc ten sam model na tym samym poziomie dostaje zawsze ten sam wynik:

```powershell
python -m minigpt.evaluation --checkpoint checkpoints\MiniGPTv2_SFT2 --effort low medium high
```

## API FastAPI

API ładuje jeden checkpoint podczas startu serwera. Wykonaj najpierw kroki instalacji i w katalogu repozytorium wskaż własny checkpoint. Gdy pojawi się pytanie, wklej pełną ścieżkę do jego katalogu:

```powershell
$checkpointPath = Read-Host "Pełna ścieżka do katalogu własnego checkpointu"
$env:MINIGPT_CHECKPOINT = (Resolve-Path $checkpointPath).Path
```

Ustawienie `MINIGPT_DEVICE` jest opcjonalne i domyślnie wynosi `cpu`. Poniższe zmienne są odczytywane przy starcie aplikacji. Wartość domyślna `MINIGPT_CHECKPOINT` wskazuje ścieżkę lokalną, ale checkpoint pod tą ścieżką nie jest dostarczany ani pobierany przez projekt.

CPU działa bez CuPy i CUDA. `MINIGPT_DEVICE` przyjmuje `cpu` albo `gpu`; wybór GPU wymaga zainstalowanego CuPy zgodnego z lokalnym CUDA. Nie trzeba ustawiać pozostałych zmiennych generowania, jeśli wystarczą wartości domyślne:

| Zmienna | Domyślna wartość | Znaczenie |
| --- | --- | --- |
| `MINIGPT_CHECKPOINT` | `checkpoints/MiniGPTv2_SFT` | Katalog checkpointu |
| `MINIGPT_DATABASE_PATH` | `data/minigpt.sqlite3` w katalogu projektu | Plik trwałej bazy SQLite |
| `MINIGPT_DEVICE` | `cpu` | Backend obliczeń: `cpu` lub `gpu` |
| `MINIGPT_MODEL_ID` | `minigpt` | ID zwracane przez endpointy modeli |
| `MINIGPT_MAX_NEW_TOKENS` | `96` | Domyślna liczba nowych tokenów |
| `MINIGPT_TEMPERATURE` | `0.0` | Domyślna temperatura; zero oznacza greedy decoding |
| `MINIGPT_TOP_K` | `10` | Domyślne top-k; ustaw `none`, aby wyłączyć |
| `MINIGPT_TOP_P` | `none` | Domyślne top-p, np. `0.9`; `none` wyłącza (żądanie może podać `top_p` w `generation`) |
| `MINIGPT_EFFORT` | `low` | Domyślny effort Best-of-N; żądanie może podać `effort` (`low`, `medium`, `high`) w `generation` |
| `MINIGPT_EFFORT_SAMPLES` | `1,4,16` | Liczba odpowiedzi dla low, medium i high |
| `MINIGPT_REPETITION_PENALTY` | `1.3` | Kara za powtarzanie tokenów; `1` wyłącza |
| `MINIGPT_MAX_ALLOWED_NEW_TOKENS` | `512` | Maksimum dozwolone w pojedynczym żądaniu |

Uruchom serwer:

```powershell
python -m uvicorn minigpt.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

Zatrzymaj go przez `Ctrl+C`. Dokumentacja Swagger UI jest dostępna pod adresem <http://127.0.0.1:8000/docs>.

### Sprawdzenie API w Swagger UI

Wybierz endpoint i kliknij **Try it out**, a następnie **Execute**.

1. `GET /api/health` — oczekiwane `200` oraz `{"status":"ok","model_loaded":true}`.
2. `GET /api/models` — oczekiwana jedna pozycja z ID ustawionym w `MINIGPT_MODEL_ID`.
3. `GET /api/models/{model_id}` — podaj `minigpt` (lub własne `MINIGPT_MODEL_ID`) i sprawdź długość kontekstu, rozmiar słownika, liczbę parametrów, tokenizer oraz urządzenie. Odpowiedź nie zawiera ścieżki checkpointu.
4. `POST /api/chat` — wklej przykładowe żądanie:

```json
{
  "messages": [
    {"role": "user", "content": "Cześć. Odpowiedz krótko po polsku."}
  ],
  "generation": {
    "max_new_tokens": 32,
    "temperature": 0.0,
    "top_k": 10
  }
}
```

Przykład z wyższą temperaturą, która zwiększa losowość odpowiedzi:

```json
{
  "messages": [
    {"role": "user", "content": "Podaj jedno ciekawe porównanie."}
  ],
  "generation": {
    "max_new_tokens": 48,
    "temperature": 0.7,
    "top_k": 10
  }
}
```

Przykład z dłuższą historią. Wiadomości muszą występować naprzemiennie, a ostatnia musi być od użytkownika:

```json
{
  "messages": [
    {"role": "user", "content": "Jakie jest największe polskie jezioro?"},
    {"role": "assistant", "content": "Śniardwy."},
    {"role": "user", "content": "W jakim regionie leży?"},
    {"role": "assistant", "content": "Na Mazurach."},
    {"role": "user", "content": "Podsumuj to jednym zdaniem."}
  ],
  "generation": {
    "max_new_tokens": 64,
    "temperature": 0.2,
    "top_k": 10
  }
}
```

Jeśli historia przekracza kontekst modelu, API usuwa najstarsze kompletne wymiany. Jeśli bieżąca wiadomość nadal się nie mieści, zwraca `413`. `max_new_tokens` nie może przekroczyć `MINIGPT_MAX_ALLOWED_NEW_TOKENS`.

## MiniGPT Studio — frontend

Frontend to osobna aplikacja React + Vite w katalogu `frontend/`. Do rozmowy potrzebuje uruchomionego API MiniGPT. Vite przekazuje żądania `/api/*` do `http://127.0.0.1:8000`, więc lokalny rozwój nie wymaga dodatkowej konfiguracji CORS.

Uruchom backend w pierwszym terminalu, zgodnie z instrukcją API powyżej:

```powershell
python -m uvicorn minigpt.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

W drugim terminalu zainstaluj zależności frontendu i uruchom serwer developerski:

```powershell
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

Otwórz adres pokazany przez Vite, domyślnie <http://127.0.0.1:5173>. Aby API działało pod innym adresem, ustaw `VITE_API_PROXY_TARGET` przed startem Vite, na przykład:

```powershell
$env:VITE_API_PROXY_TARGET = "http://127.0.0.1:8010"
pnpm dev
```

W panelu **Ustawienia generowania** przełącznik **Wysiłek (Best-of-N)** wybiera `low`, `medium` albo `high`; liczby prób pokazuje serwer. Przy `medium` i `high` odpowiedź nie pisze się na żywo: pojawia się w całości, gdy model napisze wszystkie próby i wybierze najlepszą. Przycisk zatrzymania działa jak zwykle i wybiera spośród prób napisanych do tej pory.

Testy klienta API i build produkcyjny uruchom poleceniami `pnpm test` i `pnpm build`. Zakończ oba serwery przez `Ctrl+C`. Historia rozmów jest przechowywana przez backend w lokalnej bazie SQLite (`data/minigpt.sqlite3` domyślnie); frontend pobiera ją przez API.

### Trwałe rozmowy

API zapisuje rozmowy i wiadomości w lokalnej bazie SQLite. Dostępne operacje:

| Metoda i ścieżka | Działanie | Body |
| --- | --- | --- |
| `POST /api/conversations` | Tworzy rozmowę (`201`) | Opcjonalne: `{"title":"Moja rozmowa"}`; domyślnie `Nowa rozmowa` |
| `GET /api/conversations` | Zwraca listę rozmów od ostatniej aktywności | — |
| `GET /api/conversations/{conversation_id}` | Zwraca rozmowę z wiadomościami w kolejności chronologicznej | — |
| `PATCH /api/conversations/{conversation_id}` | Zmienia tytuł rozmowy | `{"title":"Nowy tytuł"}` |
| `DELETE /api/conversations/{conversation_id}` | Usuwa rozmowę i jej wiadomości (`204`) | — |
| `POST /api/conversations/{conversation_id}/chat` | Zapisuje wiadomość użytkownika i wygenerowaną odpowiedź | `{"message":"Cześć"}`; opcjonalnie można dodać `generation` jak w `/api/chat` oraz `"replace_last_turn": true`, aby odpowiedzieć na ostatnią turę jeszcze raz (tę samą albo poprawioną wiadomość) w miejsce zapisanej |
| `PUT /api/messages/{message_id}/rating` | Ocenia odpowiedź modelu | `{"rating":1}` (dobra), `{"rating":-1,"correction":"lepsza odpowiedź"}` (słaba, poprawka opcjonalna) albo `{"rating":null}` |
| `GET /api/messages/{message_id}/tokens` | Tokeny odpowiedzi z prawdopodobieństwem i 5 alternatywami, które rozważał model | — |
| `GET /api/ratings` | Liczba ocenionych odpowiedzi i wierszy do eksportu | — |
| `GET /api/export/sft.jsonl` | Plik JSONL z ocenionymi odpowiedziami w formacie `sft_data/my_sft.jsonl` | — |

Brakujący identyfikator rozmowy zwraca `404`. Baza pozostaje lokalna i nie jest częścią repozytorium.

Każda zapisana odpowiedź ma w historii pole `stats`: liczbę wygenerowanych tokenów i czas generowania (`output_tokens`, `duration_ms`). MiniGPT Studio pokazuje z nich szybkość w tok/s. Prawdopodobieństwa tokenów są liczone przy temperaturze 1 z logitów po karze za powtórzenia, czyli pokazują, czego spodziewał się sam model, niezależnie od ustawień losowania.

Eksport bierze dobre odpowiedzi (👍) bez zmian, a słabe (👎) tylko wtedy, gdy mają poprawkę, i wtedy zamiast odpowiedzi modelu zapisuje poprawkę. Wcześniejsze tury rozmowy trafiają do pola `history` jako sam kontekst (`[użytkownik, odpowiedź, false]`, jak w `minigpt.data.dialogue`). Obecny `train_model.py` czyta z `my_sft.jsonl` tylko `prompt` i `answer`, więc wiersze można dokleić do tego pliku bez zmian.

## Kaggle Notebooks

1. Umieść repozytorium na GitHubie i utwórz Kaggle Notebook.
2. W ustawieniach notebooka włącz GPU oraz dostęp do internetu. Internet jest potrzebny do pobrania zbioru z Hugging Face. Szczegóły znajdują się w [dokumentacji Kaggle Notebooks](https://www.kaggle.com/docs/notebooks).
3. Sklonuj repozytorium i zainstaluj zależności:

```python
!git clone https://github.com/debekami/MiniGPT.git
%cd /kaggle/working/MiniGPT
!pip install -e ".[corpus]"
```

4. Sprawdź, czy CuPy widzi GPU. Jeśli go nie widzi, zainstaluj wariant CuPy pasujący do CUDA w aktualnym obrazie Kaggle.
5. Uruchom trening:

```python
!python train_model.py new
```

Kaggle nie pobiera checkpointów ani cache z GitHuba, ponieważ są ignorowane przez `.gitignore`. Pliki w `/kaggle/working` znikają po zamknięciu sesji; zostają tylko w zapisanej wersji notebooka (**Save Version**), którą można podpiąć do innego notebooka przez **Add Input**.

Pretraining w kilku sesjach:

1. Sesja bez akceleratora: `!python train_model.py prepare`, potem **Save Version**.
2. Sesja GPU T4 x2: podepnij zapisany korpus i uruchom `!python train_model.py new --data /kaggle/input/<nazwa>/corpus`.
3. Przed końcem sesji zapisz folder `/kaggle/working/checkpoints/MiniGPTv4` (Save Version albo pobranie). Checkpoint do wznowienia (`resume/`) zapisuje się co `SAVE_EVERY` kroków.
4. Następna sesja: skopiuj folder do `/kaggle/working/checkpoints/` i uruchom `!python train_model.py continue --data /kaggle/input/<nazwa>/corpus`.

Checkpointów i cache nie dodawaj do repozytorium kodu.

## Struktura projektu

```text
src/minigpt/       model, autograd, tokenizer, trening, generowanie i CLI
tests/             testy jednostkowe
experiments/       małe eksperymenty edukacyjne
evaluation/        pytania kontrolne do oceny modelu po treningu
frontend/          MiniGPT Studio (React + Vite)
sft_data/          dane do fine-tuningu pisane ręcznie (rozmowy, sytuacje, fakty)
datasets/          lokalne dane i cache pretrainingu; w repo jest tylko notatka o źródle GoLLeM
checkpoints/       lokalne checkpointy; nie są publikowane w repo
train_model.py     punkt wejścia do pretrainingu i SFT
```

## Testy

```powershell
pytest tests/ -q
```

## Dane i licencje

Kod pretrainingu pobiera strumieniowo próbkę z konfiguracji `default` zbioru GoLLeM. Dane SFT w `sft_data/` są częścią repozytorium; część z nich powstała z pomocą modeli AI. Korpusy pretrainingu, cache, checkpointy i wagi nie są częścią repozytorium. Przed rozpowszechnianiem danych lub checkpointów sprawdź warunki źródeł, z których pochodzą.

Kod projektu jest udostępniony na licencji MIT — szczegóły w pliku [`LICENSE`](LICENSE).
