# MiniGPT

MiniGPT to edukacyjny model językowy GPT napisany od podstaw. Projekt zawiera własny autograd, transformer, tokenizer BPE, optymalizator AdamW, trening na CPU przez NumPy oraz opcjonalne obliczenia GPU przez CuPy.

To mały projekt do nauki i eksperymentów. Obecna konfiguracja bazowa ma około 380 tys. parametrów, więc nie należy oczekiwać jakości dużego asystenta językowego.

## Wymagania

- Python 3.12 lub nowszy
- NumPy
- Pakiet `datasets` do pobierania korpusów z Hugging Face
- CuPy zgodne z CUDA, jeśli trening ma działać na GPU

## Instalacja lokalna

W katalogu projektu utwórz i aktywuj środowisko wirtualne.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,corpus]"
```

CuPy nie jest instalowane automatycznie, ponieważ wymagany pakiet zależy od wersji CUDA. Doinstaluj wariant zgodny ze środowiskiem, a potem sprawdź, czy GPU jest widoczne:

```powershell
python -c "import cupy as cp; print(cp.cuda.runtime.getDeviceCount())"
```

Trening w `train_model.py` domyślnie używa GPU. Jeśli chcesz trenować na CPU, ustaw `USE_GPU = False` w tym pliku. CLI generuje na CPU domyślnie; urządzenie można wybrać opcją `--device`.

## Trening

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

SFT używa zbioru [JohnTdi/polish-llm-sft-pl](https://huggingface.co/datasets/JohnTdi/polish-llm-sft-pl). Loader przekształca wiadomości `user` i `assistant` do formatu modelu i odrzuca przykłady, które nie mieszczą się w kontekście zamiast ucinać je w połowie.

Fine-tuning wczytuje model bazowy `checkpoints/gollem-corpus-16b-pl` i zapisuje osobny checkpoint `checkpoints/gollem-corpus-16b-pl_sft`. Ponowne uruchomienie `finetune` zaczyna od modelu bazowego i nadpisuje checkpoint SFT; nie kontynuuje poprzedniego SFT.

Opcja `--profile-batches` mierzy przygotowanie i czas `train_step` dla pierwszych batchy:

```powershell
python train_model.py new --profile-batches 8
```

## Generowanie tekstu

CLI domyślnie ładuje checkpoint SFT:

```powershell
python -m minigpt
```

Aby użyć modelu bazowego:

```powershell
python -m minigpt --checkpoint checkpoints/gollem-corpus-16b-pl
```

Przykład z GPU i krótszą generacją:

```powershell
python -m minigpt --device gpu --temperature 0.7 --max-new-tokens 48
```

Przydatne opcje CLI:

- `--checkpoint` — katalog checkpointu
- `--device cpu|gpu` — urządzenie generowania; domyślnie `cpu`
- `--max-new-tokens` — limit generowanych tokenów
- `--temperature` — losowość generowania; `0` wybiera najbardziej prawdopodobny token
- `--top-k` — ogranicza losowanie do najbardziej prawdopodobnych tokenów

Każda wiadomość w CLI jest osobnym promptem; historia rozmowy nie jest przekazywana do modelu.

## Kaggle Notebooks

1. Umieść repozytorium na GitHubie i utwórz Kaggle Notebook.
2. W ustawieniach notebooka włącz GPU oraz dostęp do internetu. Internet jest potrzebny do pobrania zbioru z Hugging Face. Szczegóły znajdują się w [dokumentacji Kaggle Notebooks](https://www.kaggle.com/docs/notebooks).
3. Sklonuj repozytorium i zainstaluj zależności:

```python
!git clone https://github.com/TWOJ_LOGIN/MiniGPT.git
%cd /kaggle/working/MiniGPT
!pip install -e ".[corpus]"
```

4. Sprawdź, czy CuPy widzi GPU. Jeśli go nie widzi, zainstaluj wariant CuPy pasujący do CUDA w aktualnym obrazie Kaggle.
5. Uruchom trening:

```python
!python train_model.py new
```

Kaggle nie pobiera checkpointów ani cache z GitHuba, ponieważ są ignorowane przez `.gitignore`. Do wznowienia treningu przenieś checkpoint do `checkpoints/gollem-corpus-16b-pl` z osobnego zbioru Kaggle lub zapisanego wyniku notebooka, a następnie uruchom `continue`. Zachowaj checkpointy i cache jako artefakty Kaggle — nie dodawaj ich do repozytorium kodu.

## Struktura projektu

```text
src/minigpt/       model, autograd, tokenizer, trening, generowanie i CLI
tests/             testy jednostkowe
experiments/       małe eksperymenty edukacyjne
scripts/           pomocnicze skrypty przygotowania danych
datasets/          lokalne dane i cache; nie są publikowane w repo
checkpoints/       lokalne checkpointy; nie są publikowane w repo
train_model.py     punkt wejścia do pretrainingu i SFT
```

## Testy

```powershell
pytest tests/ -q
```

## Dane i licencje

Kod pobiera dane ze zbiorów Hugging Face podczas treningu; pliki korpusów, cache i checkpointy nie są częścią repozytorium. Zachowaj informacje o źródłach i licencjach zbiorów. Karta GoLLeM opisuje różne konfiguracje i warunki dla danych, a karta SFT wskazuje wyjątki licencyjne dla części źródeł — sprawdź je przed dalszym rozpowszechnianiem danych lub wytrenowanych artefaktów.

Repozytorium nie zawiera jeszcze pliku `LICENSE` dla kodu. Dodaj wybraną licencję, jeśli chcesz określić warunki ponownego użycia projektu.
