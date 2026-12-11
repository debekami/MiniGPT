import numpy as np

from minigpt.autograd.xp import get_xp
from minigpt.data.dialogue import dialogue_pieces, encode_pieces


class InstructionDataset:
    def __init__(self, rows, tokenizer, context_length: int):
        if context_length < 4:
            raise ValueError("context_length must be at least 4")

        self.context_length = context_length
        self.samples = []
        self.dropped_prompts = 0
        self.dropped_answers = 0
        max_prompt_length = context_length - 32
        eos_id = getattr(tokenizer, "eos_id", None)

        self.trained_history_answers = 0
        for row in rows:
            prompt = str(row.get("prompt", "")).strip()
            answer = str(row.get("answer", "")).strip()
            if not prompt or not answer:
                continue

            ending = "\n" if eos_id is None else ""  # old tokenizers: no EOS
            prompt_pieces, answer_pieces = dialogue_pieces(
                {**row, "prompt": prompt, "answer": answer}, ending
            )
            encoded = encode_pieces(prompt_pieces, tokenizer)
            if encoded is None:
                # Pieces tokenize differently: train only the last answer.
                prompt_tokens = tokenizer.encode(
                    "".join(text for text, _ in prompt_pieces)
                )
                prompt_trained = [False] * len(prompt_tokens)
            else:
                prompt_tokens, prompt_trained = encoded
                self.trained_history_answers += sum(
                    1 for _, trained in prompt_pieces if trained
                )
            # What the calculator writes is given, not predicted: those
            # tokens are inputs only (see minigpt.tools.calculator).
            answer_tokens, trained = [], []
            for piece, is_trained in answer_pieces:
                piece_tokens = tokenizer.encode(piece)
                answer_tokens += piece_tokens
                trained += [is_trained] * len(piece_tokens)
            if eos_id is not None:
                answer_tokens.append(eos_id)
                trained.append(True)

            if len(prompt_tokens) > max_prompt_length:
                self.dropped_prompts += 1
                continue

            answer_limit = context_length - len(prompt_tokens)
            if len(answer_tokens) > answer_limit:
                self.dropped_answers += 1
                continue

            if not prompt_tokens or not answer_tokens:
                continue

            tokens = prompt_tokens + answer_tokens
            inputs = tokens[:-1]
            targets = tokens[1:]
            # Target i is token i + 1: the flags of every token but the first.
            loss_mask = np.asarray(
                (prompt_trained + trained)[1:], dtype=np.float32
            )

            padding = context_length - len(inputs)
            inputs = inputs + [0] * padding
            targets = targets + [0] * padding
            loss_mask = np.pad(loss_mask, (0, padding))

            self.samples.append((
                np.asarray(inputs, dtype=np.int64),
                np.asarray(targets, dtype=np.int64),
                loss_mask,
            ))

    def add_text_windows(self, windows) -> int:
        """Add plain text (token windows of context_length + 1), every token
        trained, as in pretraining. Returns the number of trained tokens."""
        added = 0
        for window in windows:
            window = np.asarray(window, dtype=np.int64)
            if len(window) != self.context_length + 1:
                raise ValueError("A text window must hold context_length + 1 tokens")
            mask = np.ones(self.context_length, dtype=np.float32)
            self.samples.append((window[:-1], window[1:], mask))
            added += self.context_length
        return added

    def trained_tokens(self) -> int:
        return int(sum(sample[2].sum() for sample in self.samples))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


class InstructionDataLoader:
    def __init__(
        self,
        dataset: InstructionDataset,
        batch_size: int,
        shuffle: bool = True,
        use_gpu: bool = False,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.use_gpu = use_gpu

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        return self.iter_epoch()

    def iter_epoch(self, seed=None, start_batch: int = 0):
        """Iterate one epoch; a seed makes the order reproducible for resume."""
        indices = np.arange(len(self.dataset))
        if self.shuffle:
            rng = np.random if seed is None else np.random.default_rng(seed)
            rng.shuffle(indices)

            # Put examples of similar length into one batch: padding is wasted
            # time. Small groups keep conversations and arithmetic mixed.
            group = 16 * self.batch_size
            lengths = [int(sample[2].nonzero()[0][-1]) for sample in self.dataset.samples]
            parts = []
            for begin in range(0, len(indices) - group + 1, group):
                part = sorted(indices[begin : begin + group], key=lengths.__getitem__)
                batches = np.array(part).reshape(-1, self.batch_size)
                parts.append(batches[rng.permutation(len(batches))].ravel())
            rest = indices[len(parts) * group :]
            indices = np.concatenate([*parts, rest])

        for start in range(
            start_batch * self.batch_size, len(indices), self.batch_size
        ):
            batch_indices = indices[start : start + self.batch_size]
            batch = [self.dataset[int(index)] for index in batch_indices]
            inputs, targets, masks = zip(*batch)
            arrays = (
                np.stack(inputs),
                np.stack(targets),
                np.stack(masks),
            )
            # Cut the padding that the whole batch shares: short examples then
            # train several times faster with exactly the same loss.
            longest = int(np.flatnonzero(arrays[2].any(axis=0))[-1]) + 1
            arrays = tuple(array[:, :longest] for array in arrays)

            if self.use_gpu:
                yield tuple(get_xp().asarray(array) for array in arrays)
            else:
                yield arrays
