from minigpt.training.early_stopping import EarlyStopping

early_stopping = EarlyStopping(
    patience=3,
    min_delta=0.0
)

losses = [
    2.626143,
    2.537642,
    2.650776,
    2.805692,
    2.990714,
    3.184589
]

for epoch, loss in enumerate(losses, start=1):
    improved = early_stopping.step(loss)

    print(
        f"Epoch {epoch} | "
        f"Loss: {loss:.6f} | "
        f"Improved: {improved} | "
        f"Counter: {early_stopping.counter}"
    )

    if early_stopping.should_stop:
        print("Early stopping triggered!")
        break

print("\nBest loss:", early_stopping.best_loss)