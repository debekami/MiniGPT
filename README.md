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

### Kilka kart graficznych

`NUM_GPUS` w `train_model.py` (albo opcja `--gpus N`) ustala, na ilu kartach trenuje model. Domyślnie `2`, pod Kaggle z akceleratorem **GPU T4 x2**. Każda karta trzyma kopię modelu i liczy własne `BATCH_SIZE` przykładów (w SFT `FINETUNE_BATCH_SIZE`); karta 0 uśrednia gradienty, robi krok optymalizatora i kopiuje nowe wagi na pozostałe karty. Krok jest więc taki sam, jak na jednej karcie z batchem `NUM_GPUS` razy większym — dlatego epoka ma tyle razy mniej kroków. Walidacja, ocena i zapis checkpointów działają na karcie 0, a checkpointy mają ten sam format co przy jednej karcie.

`--gpus 1` przywraca dotychczasowy trening na jednej karcie. Przy `USE_GPU = False` `NUM_GPUS` jest pomijane. Zmiana liczby kart przy wznawianiu przerwanej epoki zaczyna tę epokę od początku, bo zmienia się podział na batche.

Na Kaggle z dwiema kartami można sprawdzić, że dwie karty liczą to samo co jedna: `!python -m pytest tests/test_data_parallel.py -q` (na komputerze bez dwóch GPU ten test jest pomijany).

### Pretraining od początku

```powershell
python train_model.py new
```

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

Wszystkie dane SFT pisane ręcznie leżą w repozytorium w folderze `sft_data/` (opis niżej), więc na Kaggle nie trzeba ich wgrywać osobno. Skrypt wczytuje model bazowy ze ścieżki `/kaggle/working/checkpoints/MiniGPTv2` (`CHECKPOINT_PATH`) i zapisuje wynik w `/kaggle/working/checkpoints/MiniGPTv2_SFT5` (`FINETUNE_CHECKPOINT_PATH`). Są to ścieżki środowiska Kaggle; model bazowy trzeba przygotować osobno.

| Plik lub folder w `sft_data/` | Zawartość | Ustawienie |
| --- | --- | --- |
| `my_sft.jsonl` | rozmowy `{"prompt", "answer"}` | `FINETUNE_DATASET_ID`, `FINETUNE_CHAT_REPEATS` |
| `rozmowy/krotkie.txt` | krótkie wiadomości: „hej”, „ok”, „dzięki”, „pa” | zawsze |
| `rozmowy/odpowiedzi_na_odpowiedz.txt` | odpowiedzi na wypowiedź asystenta | `FINETUNE_MULTI_TURN` |
| `sytuacje/*.txt` | sytuacje (smutek, sukces, pytania o model…) w wielu sformułowaniach | `FINETUNE_INTENT_REPEATS` |
| `wiedza/*.txt` | kraje, miejsca, zwierzęta, słówka, fakty | `FINETUNE_KNOWLEDGE_REPEATS` |

Każdy plik zaczyna się komentarzem (`#`) z opisem formatu. Kod w `src/minigpt/data/` tylko zamienia te dane na przykłady treningowe: układa pytania o fakty z szablonów, dodaje warianty pisowni („czesc”, bez kropki) i rozmowy wieloturowe, a działania matematyczne (`FINETUNE_MATH_EXAMPLES`) generuje sam, bo wyniki muszą być policzone. Ustawienie `0` wyłącza dany rodzaj danych. W plikach sytuacji część sformułowań każdej sytuacji trafia tylko do walidacji, więc ocena epoki sprawdza, czy model rozumie sytuację, a nie tylko zapamiętane zdanie. Pytania z `evaluation/questions.jsonl` nigdy nie trafiają do treningu. Kod `InstructionDataset` przetwarza przykłady `user`/`assistant` i odrzuca te, które nie mieszczą się w kontekście. Po zakończeniu fine-tuningu skrypt uruchamia ocenę modelu na pytaniach z `evaluation/questions.jsonl`.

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

CLI przekazuje historię bieżącej sesji w promptach i usuwa najstarsze zakończone wymiany, gdy przekroczony jest limit kontekstu.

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
| `POST /api/conversations/{conversation_id}/chat` | Zapisuje wiadomość użytkownika i wygenerowaną odpowiedź | `{"message":"Cześć"}`; opcjonalnie można dodać `generation` jak w `/api/chat` |

Brakujący identyfikator rozmowy zwraca `404`. Baza pozostaje lokalna i nie jest częścią repozytorium.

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

Kaggle nie pobiera checkpointów ani cache z GitHuba, ponieważ są ignorowane przez `.gitignore`. Do wznowienia treningu przenieś checkpoint do ścieżki z `CHECKPOINT_PATH` (obecnie `/kaggle/working/checkpoints/MiniGPTv2`) z osobnego zbioru Kaggle lub zapisanego wyniku notebooka, a następnie uruchom `continue`. Zachowaj checkpointy i cache jako artefakty Kaggle — nie dodawaj ich do repozytorium kodu.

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
