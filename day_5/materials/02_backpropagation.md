# What is backpropagation?

About 7 minutes to read. Read [What is a loss function?](01_loss_function.md) first.

## In short

The loss tells the network that it was wrong. Backpropagation works out how much each weight is to blame, so we know which way to change each one.

It is called "back" because we start at the error, on the output side, and work backwards to the input.

## An everyday version

A restaurant gets a complaint: the curry was too salty. You trace it back. The waiter only carried it. The cook finished it with a normal amount of salt. The person who made the sauce put in double.

You change the sauce a lot, the cook a little, and the waiter not at all. Backpropagation does the same with weights.

## The four steps

1. Forward: send the input through the network and get a guess.
2. Loss: measure how wrong the guess is.
3. Backward: for each weight, work out how the loss would change if that weight grew a little. This number is called the gradient.
4. Update: move each weight a small step in the direction that lowers the loss. This is gradient descent.

Backpropagation is step 3.

## With one weight

This is the example from class. The model is `guess = w * x`, with `x = 2`, the right answer `3`, and `w` starting at `0.5`.

| Step | Calculation | Result |
|---|---|---|
| Forward | 0.5 × 2 | guess = 1 |
| Loss | (1 - 3)² | 4 |
| Backward | 2 × (guess - answer) × x = 2 × (1 - 3) × 2 | gradient = -8 |
| Update, learning rate 0.1 | 0.5 - 0.1 × (-8) | w = 1.3 |
| Check | (1.3 × 2 - 3)² | loss = 0.16 |

How to read the gradient: it is negative, which means increasing `w` will reduce the loss. So we increased `w`.

## With two layers

Now there are two weights, one after the other. This is where "backwards" starts to make sense.

```
x = 2  --( w1 = 0.5 )-->  h = 1  --( w2 = 1 )-->  guess = 1     answer = 3
```

`h` is the hidden neuron: `ReLU(w1 * x)`.

Forward, left to right: `h` = 1, guess = 1, loss = (1 - 3)² = 4.

Backward, right to left:

1. How does the loss change with the guess? `2 × (1 - 3)` = -4
2. How much is `w2` to blame? It multiplied `h`, so `-4 × h` = -4
3. How much is `h` to blame? It was multiplied by `w2`, so `-4 × w2` = -4
4. How much is `w1` to blame? It multiplied `x`, so `-4 × x` = -8

Notice that step 4 reused the answer from step 3. Each layer takes the blame handed to it from the layer after and passes a share further back. With 100 layers it is the same move, 100 times.

Update, with learning rate 0.05:

- `w2` = 1 - 0.05 × (-4) = 1.2
- `w1` = 0.5 - 0.05 × (-8) = 0.9

Run it forward again: `h` = 1.8, guess = 2.16, loss = 0.71. One round took the loss from 4 to 0.71.

(In calculus this is called the chain rule, if you want to look it up.)

## Do I have to do this by hand?

No. In Keras all four steps, for every weight and every batch, happen inside one line:

```python
model.fit(X_train, y_train, epochs=100)
```

It is still worth understanding, because when training goes wrong (the loss won't fall, or it explodes) this is the process you are debugging.

## Check yourself

1. A weight has a gradient of +5. Should we increase it or decrease it?
2. A weight has a gradient of 0. What happens to it in the update?
3. In the two-layer example, what would `w1`'s gradient be if `x` were 0? Why does that make sense?

## If you want more

- [What is backpropagation really doing?](https://www.youtube.com/watch?v=Ilg3gGewQ5U) by 3Blue1Brown
- [TensorFlow Playground](https://playground.tensorflow.org) to watch weights change while a network trains
