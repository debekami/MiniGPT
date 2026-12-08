import numpy as np
import time

from minigpt.autograd.xp import get_xp

from minigpt.models.gpt import GPT
from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_losses import sparse_cross_entropy
from minigpt.autograd.grad_mode import no_grad, is_grad_enabled
from minigpt.training.early_stopping import EarlyStopping
from minigpt.serialization.checkpoint import (
    save_checkpoint,
    save_training_checkpoint,
)


class GPTTrainer:
    def __init__(self, model: GPT, optimizer):
        self.model = model
        self.optimizer = optimizer
        

    @staticmethod
    def _synchronize_device():
        backend = get_xp()
        if hasattr(backend, "cuda"):
            backend.cuda.get_current_stream().synchronize()

    def train_step(
        self,
        inputs,
        targets,
        defer_metrics: bool = False,
        target_mask=None,
    ):
        if not is_grad_enabled():
            raise RuntimeError("Cannot train with gradients disabled")
        self.model.set_training(True)
        self.optimizer.zero_grad()
        
        logits = self.model(inputs)
        
        loss = sparse_cross_entropy(logits, targets, mask=target_mask)
        
        loss.backward()
        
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
    ):
        if epochs <= 0:
            raise ValueError("epochs must be greater than zero")
        if profile_batches < 0:
            raise ValueError("profile_batches must be >= 0")
        if start_epoch < 0:
            raise ValueError("start_epoch must be >= 0")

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

        for run_epoch in range(epochs):
            epoch = start_epoch + run_epoch
            total_loss = None
            total_correct = None
            total_tokens = 0

            batch_prep_times = []
            train_step_times = []
            batch_iterator = iter(dataloader)
            profile_boundary = time.perf_counter()
            batch_index = 0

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
                early_stopping.step(metrics["loss"])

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
                for batch in dataloader:
                    if len(batch) == 2:
                        inputs, targets = batch
                        target_mask = None
                    elif len(batch) == 3:
                        inputs, targets, target_mask = batch
                    else:
                        raise ValueError("Validation batches must contain 2 or 3 arrays")

                    logits = self.model(inputs)
                
                    loss = sparse_cross_entropy(logits, targets, mask=target_mask)
                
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
            
        loss = float(total_loss / total_tokens)
        accuracy = float(total_correct / total_tokens)
        perplexity = np.exp(loss)
        
        return {
            "loss": float(loss),
            "accuracy": float(accuracy),
            "perplexity": float(perplexity)
        }
