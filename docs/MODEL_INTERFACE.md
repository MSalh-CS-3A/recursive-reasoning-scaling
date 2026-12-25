# Model interface (issue #13)

Status: adopted in [PR #21](https://github.com/MSalh-CS-3A/recursive-reasoning-scaling/pull/21) for [issue #13](https://github.com/MSalh-CS-3A/recursive-reasoning-scaling/issues/13). Which models we train is discussed separately in [issue #20](https://github.com/MSalh-CS-3A/recursive-reasoning-scaling/issues/20); this interface does not depend on that choice. Code: [`src/models/interface.py`](../src/models/interface.py), tests: [`tests/test_model_interface.py`](../tests/test_model_interface.py).

## Call signature

| Call | Output | Meaning |
|---|---|---|
| `model(x)` | `[B, 1, H, W]` | logits at the model's default budget (its training iteration count) |
| `model(x, steps=T)` | `[B, 1, H, W]` | logits after `T` iterations |
| `model(x, steps=T, return_all=True)` | `[B, T, 1, H, W]` | logits after iterations `1, 2, ..., T` |

`x` is float32 `[B, 3, H, W]` with channels wall, start, goal, as returned by `MazeDataset`. `H` and `W` are not fixed, so the same model runs on the 15x15 training grids and on the 21x21 and 31x31 test grids.

```mermaid
flowchart TB
    X["x [B, 3, H, W]<br/>wall · start · goal"] --> H0["initial state h₀"]
    subgraph IT["same block, applied T times"]
        direction LR
        S1["iteration 1"] --> S2["iteration 2"] --> SD["…"] --> ST["iteration T"]
    end
    H0 --> S1
    S1 --> Z1["z₁"]
    S2 --> Z2["z₂"]
    ST --> ZT["z_T"]
    Z1 & Z2 & ZT --> ALL["return_all=True<br/>[B, T, 1, H, W]"]
    ZT --> LAST["default<br/>[B, 1, H, W]"]
```

## Conventions

1. **Logits, not probabilities.** Outputs are raw scores before the sigmoid. The evaluator selects pixels with `logit >= log(τ / (1 − τ))` ([LOSS_AND_EVALUATION.md](LOSS_AND_EVALUATION.md)); probabilities would be thresholded wrongly without any error.
2. **Index `t − 1` holds iteration `t`.** The sequence starts after the first application of the iterated block. The readout of the initial state `h₀` is not included, so the time axis has exactly `T` entries.
3. **No dependence on the total budget.** The logits after `t` iterations are the same whether the model was asked for `t` or for `T > t` iterations. This rules out, for example, step sizes or schedules that depend on `T`. It makes one forward pass at the largest budget equivalent to every smaller budget.
4. **Models that do not iterate** ignore `steps` and return a time axis of length 1 with `return_all=True`.
5. **No architecture or loss is prescribed.** The training loop chooses which steps enter the loss.

## Training

Call the model with `return_all=True` and reduce the sequence in the loss. When two models differ only by supervision, both use this same call and only the reduction changes, so their forward and backpropagation stay identical.

```python
seq = model(x, steps=T_train, return_all=True)            # [B, T, 1, H, W]
loss_last = loss_fn(seq[:, -1], y)                         # last iteration only
loss_mean = torch.stack([loss_fn(seq[:, t], y) for t in range(seq.shape[1])]).mean()  # every iteration
```

`loss_fn` is the per-step loss of [LOSS_AND_EVALUATION.md](LOSS_AND_EVALUATION.md), applied to `[B, 1, H, W]` logits. The only overhead of `return_all=True` is one readout call per iteration.

## Evaluation

Evaluate the feedforward baseline M0 once per batch. Its single prediction has no iteration budget.

```python
from src.evaluation import evaluate_batch

model.eval()
with torch.no_grad():
    logits = model(x)                                     # [B, 1, H, W]
summary, records = evaluate_batch(x, y, logits, optimal_lengths=lengths)
```

For recurrent models M1 and M2, one pass at the largest budget gives every budget:

```python
from src.evaluation import evaluate_iterations
from src.models import select_iterations

model.eval()
with torch.no_grad():
    seq = model(x, steps=64, return_all=True)              # iterations 1..64

# Every integer iteration: exact first success (LOSS_AND_EVALUATION.md, section 4)
all_steps = evaluate_iterations(x, y, seq, optimal_lengths=lengths)

# Reported budgets: solve curve, transitions and overthinking between these budgets
budgets = [1, 2, 4, 8, 16, 32, 64]
report = evaluate_iterations(
    x, y, select_iterations(seq, budgets), iterations=budgets,
    optimal_lengths=lengths, train_iterations=T_train,
)
```

`select_iterations` turns iteration labels into indices (`t → t − 1`) so the conversion is written once. Without it, passing all 64 steps with default labels would measure transitions between consecutive iterations (1→2, 2→3, …) instead of between the reported budgets (4→8, 8→16, …).

Latency and memory per budget must still be measured with separate calls `model(x, steps=t)`, since the single pass only measures the cost of 64 iterations.

## Checking a model

Each model's tests should call `check_model_contract` with `steps >= 2`. At one iteration both model types return a sequence of length 1, so the checker cannot distinguish them. Calling `model(x, steps=1)` is valid for inference.

```python
from src.models import check_model_contract

assert check_model_contract(model, x, steps=16) is True     # False for a model that does not iterate
```

It runs in eval mode without gradients, restores the previous mode, and checks:

- the shapes and dtype of the three calls and that the outputs are finite;
- that the last step of `return_all=True` equals `model(x, steps=T)`;
- that the sequence has `T` steps (catches an extra `h₀` readout) or 1 for a model that does not iterate;
- that `model(x, steps=t)` equals step `t` of the `T`-step sequence for `t = 1` and `t = T // 2` by default (convention 3).

It cannot tell logits from probabilities in general; it only detects the case where the two outputs disagree. Convention 1 relies on review.
