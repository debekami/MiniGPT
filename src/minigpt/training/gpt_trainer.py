import numpy as np
import time

from minigpt.autograd.xp import get_xp

from minigpt.models.gpt import GPT
from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_losses import sparse_cross_entropy
from minigpt.autograd.tensor_optim import clip_grad_norm
from minigpt.autograd.grad_mode import no_grad, is_grad_enabled
from minigpt.training.data_parallel import DataParallel
from minigpt.training.early_stopping import EarlyStopping
from minigpt.serialization.checkpoint import (
    save_checkpoint,
    save_training_checkpoint,
)


class GPTTrainer:
    def __init__(
        self,
        model: GPT,
        optimizer,
        max_grad_norm: float | None = None,
        data_parallel: DataParallel | None = None,
    ):
        """data_parallel splits every training batch between several GPUs.

        The model and the optimizer stay on GPU 0; validation runs there too.
        """
        if data_parallel is not None and data_parallel.model is not model:
            raise ValueError("data_parallel must wrap the trained model")
        self.model = model
        self.optimizer = optimizer
        self.max_grad_norm = max_grad_norm
        self.data_parallel = data_parallel
        self.last_grad_norm = None
        self._train_data_checked = False

    @staticmethod
    def _require_finite(*values):
        if not all(np.isfinite(float(value)) for value in values):
            raise FloatingPointError(
                "Loss lub gradient nie jest skończoną liczbą (NaN/inf). "
                "Trening przerwany; ostatni zapisany checkpoint jest nienaruszony."
            )

    def _synchronize_device(self):
        if self.data_parallel is not None:
            self.data_parallel.synchronize()
            return
        backend = get_xp()
        if hasattr(backend, "cuda"):
            backend.cuda.get_current_stream().synchronize()

    def _parallel_train_step(self, inputs, targets, defer_metrics, target_mask):
        parallel = self.data_parallel
        with parallel.device(0):
            self.optimizer.zero_grad()
            loss, correct, count = parallel.forward_backward(
                inputs,
                targets,
                target_mask,
                validate=not self._train_data_checked,
            )
            self._train_data_checked = True
            if self.max_grad_norm is not None:
                self.last_grad_norm = clip_grad_norm(
                    self.optimizer.parameters, self.max_grad_norm
                )
            self.optimizer.step()
        parallel.broadcast_parameters()

        if defer_metrics:
            return loss, correct, count
        return float(loss), int(correct), int(count)

    def train_step(
        self,
        inputs,
        targets,
        defer_metrics: bool = False,
        target_mask=None,
    ):
        if not is_grad_enabled():
            raise RuntimeError("Cannot train with gradients disabled")
        if self.data_parallel is not None:
            return self._parallel_train_step(
                inputs, targets, defer_metrics, target_mask
            )
        self.model.set_training(True)
        self.optimizer.zero_grad()
        
        logits = self.model(inputs)
        
        # Full checks only on the first batch; fit() watches for NaN later.
        loss = sparse_cross_entropy(
            logits,
            targets,
            mask=target_mask,
            validate=not self._train_data_checked,
        )
        self._train_data_checked = True
        
        loss.backward()

        if self.max_grad_norm is not None:
            self.last_grad_norm = clip_grad_norm(
                self.optimizer.parameters, self.max_grad_norm
            )
        
        self.optimizer.step()
        
        predictions = logits.data.argmax(axis=-1)
        targets_xp = get_xp().asarray(targets)
        if target_mask is None:
            correct = (predictions == targets_xp).sum()
            count = targets.size
        else:
            mask_xp = get_xp().asarray(target_mask, dtype=get_xp().float32)
            correct = ((predictions == targets_xp) * mask_xp).sum()
            count = mask_xp.sum()

        if defer_metrics:
            return loss.data, correct, count

        return float(loss.data), int(correct), int(count)

    def fit(
        self,
        dataloader,
        epochs: int,
        verbose: bool = True,
        validation_loader=None,
        early_stopping: EarlyStopping | None = None,
        checkpoint_path: str | None = None,
        tokenizer=None,
        profile_batches: int = 0,
        resume_checkpoint_path: str | None = None,
        start_epoch: int = 0,
        best_val_loss: float | None = None,
        early_stopping_state: dict | None = None,
        log_every: int = 0,
        save_every: int = 0,
        start_batch: int = 0,
        shuffle_seed: int | None = None,
        checkpoint_metadata: dict | None = None,
        lr_schedule=None,
        eval_every: int = 0,
        epoch_score=None,
    ):
        """Train the model.

        ``epoch_score()`` returns (score, description) after each epoch; the
        highest score then decides about the best model instead of the
        validation loss, and history["best_val_loss"] is the negated score.
        """
        if epoch_score is not None and eval_every:
            raise ValueError("epoch_score cannot be combined with eval_every")
        if epochs <= 0:
            raise ValueError("epochs must be greater than zero")
        if profile_batches < 0:
            raise ValueError("profile_batches must be >= 0")
        if start_epoch < 0:
            raise ValueError("start_epoch must be >= 0")
        if min(log_every, save_every, eval_every, start_batch) < 0:
            raise ValueError(
                "log_every, save_every, eval_every and start_batch must be >= 0"
            )
        if start_batch and shuffle_seed is None:
            raise ValueError("Resuming inside an epoch requires shuffle_seed")
        if start_batch and start_batch >= len(dataloader):
            raise ValueError("start_batch must be smaller than the epoch length")

        if len(dataloader) == 0:
            raise ValueError("DataLoader is empty")
        
        history = {
            "loss": [],
            "accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
            "val_perplexity": [],
            "profile": None
        }
        
        if early_stopping is not None and validation_loader is None:
            raise ValueError("Early stopping requires validation data")

        if checkpoint_path is not None:
            if tokenizer is None or validation_loader is None:
                raise ValueError(
                    "Checkpoint requires tokenizer and validation data"
                )

        if resume_checkpoint_path is not None:
            if tokenizer is None or validation_loader is None:
                raise ValueError(
                    "Resume checkpoint requires tokenizer and validation data"
                )

        if early_stopping is not None:
            if early_stopping_state is not None:
                early_stopping.load_state_dict(early_stopping_state)
            elif start_epoch == 0:
                early_stopping.reset()
        
        best_val_loss = (
            float(best_val_loss)
            if best_val_loss is not None
            else float("inf")
        )
        best_epoch = start_epoch if np.isfinite(best_val_loss) else None
        if self.data_parallel is not None:
            # The weights may have changed since the replicas were made
            # (a loaded checkpoint, an earlier fit).
            self.data_parallel.broadcast_parameters()

        for run_epoch in range(epochs):
            epoch = start_epoch + run_epoch
            total_loss = None
            total_correct = None
            total_tokens = 0
            # Any NaN/inf gradient norm in the epoch makes this sum non-finite.
            total_norm = 0.0

            batch_prep_times = []
            train_step_times = []
            # Only the first epoch of a run can start in the middle.
            first_batch = start_batch if run_epoch == 0 else 0
            if shuffle_seed is None:
                batch_iterator = iter(dataloader)
            else:
                batch_iterator = dataloader.iter_epoch(
                    seed=[shuffle_seed, epoch],
                    start_batch=first_batch,
                )
            profile_boundary = time.perf_counter()
            batch_index = 0
            batches_per_epoch = len(dataloader)
            window_loss = window_correct = window_tokens = 0
            window_norm = 0.0
            window_steps = 0
            window_start = time.perf_counter()

            while True:
                try:
                    batch = next(batch_iterator)
                except StopIteration:
                    break

                if len(batch) == 2:
                    inputs, targets = batch
                    target_mask = None
                elif len(batch) == 3:
                    inputs, targets, target_mask = batch
                else:
                    raise ValueError("Training batches must contain 2 or 3 arrays")

                batch_ready = time.perf_counter()
                should_profile = run_epoch == 0 and batch_index < profile_batches
                if should_profile:
                    batch_prep_times.append(batch_ready - profile_boundary)

                if lr_schedule is not None:
                    self.optimizer.learning_rate = lr_schedule(self.optimizer.t)

                train_start = batch_ready
                loss, correct, count = self.train_step(
                    inputs,
                    targets,
                    defer_metrics=True,
                    target_mask=target_mask,
                )

                if should_profile:
                    self._synchronize_device()
                    profile_boundary = time.perf_counter()
                    train_step_times.append(profile_boundary - train_start)

                weighted_loss = loss * count
                total_loss = (
                    weighted_loss
                    if total_loss is None
                    else total_loss + weighted_loss
                )
                total_correct = (
                    correct
                    if total_correct is None
                    else total_correct + correct
                )
                total_tokens += count
                batch_index += 1
                grad_norm = self.last_grad_norm
                if grad_norm is not None:
                    total_norm = total_norm + grad_norm

                step = first_batch + batch_index
                if verbose and log_every:
                    window_loss = window_loss + weighted_loss
                    window_correct = window_correct + correct
                    window_tokens = window_tokens + count
                    if grad_norm is not None:
                        window_norm = window_norm + grad_norm
                    window_steps += 1
                    if step % log_every == 0 or step == batches_per_epoch:
                        # float() waits for the GPU, so the timing is real.
                        tokens = float(window_tokens)
                        mean_loss = float(window_loss) / tokens
                        mean_accuracy = float(window_correct) / tokens
                        self._require_finite(mean_loss, window_norm)
                        norm_text = (
                            f"grad {float(window_norm) / window_steps:.2f} | "
                            if grad_norm is not None
                            else ""
                        )
                        elapsed = max(time.perf_counter() - window_start, 1e-9)
                        seconds_per_step = elapsed / window_steps
                        eta = int(seconds_per_step * (batches_per_epoch - step))
                        print(
                            f"[epoka {epoch + 1} | krok {step}/{batches_per_epoch}] "
                            f"loss {mean_loss:.4f} | acc {mean_accuracy:.2%} | "
                            f"lr {self.optimizer.learning_rate:.2e} | "
                            f"{norm_text}"
                            f"{seconds_per_step:.3f} s/krok | "
                            f"{tokens / elapsed:,.0f} tok/s | "
                            f"do końca epoki {eta // 3600}h {eta % 3600 // 60:02d}m",
                            flush=True,
                        )
                        window_loss = window_correct = window_tokens = 0
                        window_norm = 0.0
                        window_steps = 0
                        window_start = time.perf_counter()

                if (
                    eval_every
                    and validation_loader is not None
                    and step % eval_every == 0
                    and step < batches_per_epoch
                ):
                    # Never save NaN weights as the best model.
                    self._require_finite(total_loss, total_norm)
                    eval_start = time.perf_counter()
                    mid_metrics = self.evaluate(validation_loader)
                    improved = mid_metrics["loss"] < best_val_loss
                    if improved:
                        best_val_loss = mid_metrics["loss"]
                        best_epoch = epoch + 1
                        if checkpoint_path is not None:
                            save_checkpoint(self.model, tokenizer, checkpoint_path)
                    eval_time = time.perf_counter() - eval_start
                    window_start += eval_time
                    profile_boundary += eval_time
                    if verbose:
                        print(
                            f"[epoka {epoch + 1} | krok {step}/{batches_per_epoch}] "
                            f"WALIDACJA loss {mid_metrics['loss']:.4f} | "
                            f"acc {mid_metrics['accuracy']:.2%} | "
                            f"PPL {mid_metrics['perplexity']:.2f} | "
                            f"{eval_time:.1f} s"
                            + (" | nowy najlepszy" if improved else ""),
                            flush=True,
                        )

                if (
                    save_every
                    and resume_checkpoint_path is not None
                    and step % save_every == 0
                    and step < batches_per_epoch
                ):
                    # Never overwrite a good checkpoint with NaN weights.
                    self._require_finite(total_loss, total_norm)
                    save_start = time.perf_counter()
                    metadata = dict(checkpoint_metadata or {})
                    if shuffle_seed is not None:
                        metadata.update(
                            batch_in_epoch=step,
                            batches_per_epoch=batches_per_epoch,
                            shuffle_seed=shuffle_seed,
                        )
                    save_training_checkpoint(
                        self.model,
                        tokenizer,
                        self.optimizer,
                        epoch,
                        resume_checkpoint_path,
                        best_val_loss=best_val_loss,
                        early_stopping=early_stopping,
                        extra_metadata=metadata,
                    )
                    save_time = time.perf_counter() - save_start
                    window_start += save_time
                    profile_boundary += save_time
                    if verbose:
                        print(
                            f"[epoka {epoch + 1} | krok {step}/{batches_per_epoch}] "
                            f"zapisano checkpoint ({save_time:.1f} s)",
                            flush=True,
                        )

            if run_epoch == 0 and train_step_times:
                history["profile"] = {
                    "batch_prep_seconds": batch_prep_times,
                    "train_step_seconds": train_step_times
                }
                print(
                    f"Profilowanie pierwszych {len(train_step_times)} batchy "
                    f"(z synchronizacją GPU):"
                )
                for index, (prep_time, step_time) in enumerate(
                    zip(batch_prep_times, train_step_times),
                    start=1
                ):
                    print(
                        f"  Batch {index}: przygotowanie {prep_time:.3f} s, "
                        f"train_step {step_time:.3f} s"
                    )
                if len(train_step_times) > 1:
                    steady_times = train_step_times[1:]
                    print(
                        "  Średni train_step bez pierwszego batcha "
                        f"(rozgrzewkowego): "
                        f"{sum(steady_times) / len(steady_times):.3f} s"
                    )

            if total_loss is None or total_tokens <= 0:
                raise ValueError("Training epoch contained no active tokens")
            self._require_finite(total_loss, total_norm)
            epoch_loss = float(total_loss / total_tokens)
            epoch_accuracy = float(total_correct / total_tokens)
            
            metrics = None
            if validation_loader is not None:
                metrics = self.evaluate(validation_loader)

                history["val_loss"].append(metrics["loss"])

                history["val_accuracy"].append(
                    metrics["accuracy"]
                )

                history["val_perplexity"].append(
                    metrics["perplexity"]
                )
                
                val_loss = metrics["loss"]
                if epoch_score is not None:
                    score, description = epoch_score()
                    val_loss = -score
                    if verbose:
                        print(description, flush=True)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_epoch = epoch + 1

                    if checkpoint_path is not None:
                        save_checkpoint(
                            self.model,
                            tokenizer,
                            checkpoint_path
                        )

                        if verbose:
                            print("New best checkpoint saved!")
            
            history["loss"].append(epoch_loss)
            history["accuracy"].append(epoch_accuracy)
            
            if verbose:
                print(
                    f"Epoch {epoch + 1}/{start_epoch + epochs} | "
                    f"Loss: {epoch_loss:.6f} | "
                    f"Accuracy: {epoch_accuracy:.2%}"
                )

                if validation_loader is not None:
                    print(
                        f"Validation | "
                        f"Loss: {metrics['loss']:.6f} | "
                        f"Accuracy: {metrics['accuracy']:.2%} | "
                        f"PPL: {metrics['perplexity']:.4f}"
                    )
                    
            should_stop = False
            if early_stopping is not None:
                early_stopping.step(val_loss)

                if verbose:
                    print(
                        f"Early stopping counter: "
                        f"{early_stopping.counter}/"
                        f"{early_stopping.patience}"
                    )

                should_stop = early_stopping.should_stop

            if resume_checkpoint_path is not None:
                save_training_checkpoint(
                    self.model,
                    tokenizer,
                    self.optimizer,
                    epoch + 1,
                    resume_checkpoint_path,
                    best_val_loss=best_val_loss,
                    early_stopping=early_stopping,
                    extra_metadata=checkpoint_metadata,
                )

            if should_stop:
                if verbose:
                    print("Early stopping triggered!")
                break
        
        history["best_epoch"] = best_epoch
        history["best_val_loss"] = (
            best_val_loss if best_epoch is not None else None
        )
    
        return history
    
    def evaluate(self, dataloader):
        if len(dataloader) == 0:
            raise ValueError("DataLoader is empty")
        
        total_loss = None
        total_correct = None
        total_tokens = 0

        previous_modes = [block.training for block in self.model.blocks]
        self.model.set_training(False)

        try:
            with no_grad():
                for batch_number, batch in enumerate(dataloader):
                    if len(batch) == 2:
                        inputs, targets = batch
                        target_mask = None
                    elif len(batch) == 3:
                        inputs, targets, target_mask = batch
                    else:
                        raise ValueError("Validation batches must contain 2 or 3 arrays")

                    logits = self.model(inputs)
                
                    loss = sparse_cross_entropy(
                        logits,
                        targets,
                        mask=target_mask,
                        validate=batch_number == 0,
                    )
                
                    predictions = logits.data.argmax(axis=-1)
                    targets_xp = get_xp().asarray(targets)
                    if target_mask is None:
                        correct = (predictions == targets_xp).sum()
                        count = targets_xp.size
                    else:
                        mask_xp = get_xp().asarray(target_mask, dtype=get_xp().float32)
                        correct = ((predictions == targets_xp) * mask_xp).sum()
                        count = mask_xp.sum()
                
                    weighted_loss = loss.data * count
                    total_loss = (
                        weighted_loss
                        if total_loss is None
                        else total_loss + weighted_loss
                    )
                    total_correct = (
                        correct
                        if total_correct is None
                        else total_correct + correct
                    )
                    total_tokens += count
        finally:
            for block, training_mode in zip(self.model.blocks, previous_modes):
                block.training = training_mode

        if total_loss is None or total_tokens <= 0:
            raise ValueError("Validation data contained no active tokens")
            
        self._require_finite(total_loss)
        loss = float(total_loss / total_tokens)
        accuracy = float(total_correct / total_tokens)
        perplexity = np.exp(loss)
        
        return {
            "loss": float(loss),
            "accuracy": float(accuracy),
            "perplexity": float(perplexity)
        }
