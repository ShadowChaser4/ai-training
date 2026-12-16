# What is a loss function?

About 5 minutes to read.

## In short

A loss function takes the network's guess and the right answer, and gives back one number that says how wrong the guess was. Big number, bad guess. Zero, perfect guess.

Training a network means changing its weights until that number is small.

## Why do we need one?

A network starts with random weights, so its first guesses are nonsense. To improve, it needs to know two things: am I wrong, and by how much? The loss answers both.

Think of the game where you look for something and a friend says "colder" or "warmer". The loss is your friend.

## Loss for a number (regression)

We want to predict a house price, in lakhs. We use mean squared error, `mse`:

1. Take the difference between the guess and the answer.
2. Square it.
3. Average that over all the houses.

| Real price | Guess | Difference | Squared |
|---:|---:|---:|---:|
| 50 | 48 | -2 | 4 |
| 80 | 83 | 3 | 9 |
| 65 | 55 | -10 | 100 |

Loss = (4 + 9 + 100) / 3 = 37.7

Why square it? Two reasons. A miss of -10 and a miss of +10 are equally bad, and squaring removes the sign. And big misses get punished much more: the third house alone is most of the loss.

## Loss for a yes or no answer (classification)

Will this customer leave? The network answers with a probability, and we use `binary_crossentropy`.

Say the customer really did leave:

| Network says "leaves" with | How we'd describe it | Loss |
|---:|---|---:|
| 90% | confident and right | 0.11 |
| 60% | unsure but right | 0.51 |
| 10% | confident and wrong | 2.30 |

The formula is `-log(probability given to the right answer)`. You don't need to memorise it. Remember the shape: being confident and wrong costs a lot.

## Which one do I use?

| You are predicting | Output activation | Loss in Keras |
|---|---|---|
| A number | `linear` | `mse` |
| Yes or no | `sigmoid` | `binary_crossentropy` |
| One of several classes | `softmax` | `sparse_categorical_crossentropy` |

In code, it is one argument:

```python
model.compile(optimizer="adam", loss="mse")
```

## Loss or accuracy?

Accuracy is for us to read. Loss is for the network to learn from.

Accuracy only changes when a guess flips from wrong to right. If the network goes from 10% sure to 40% sure about the right answer, accuracy doesn't move, but the loss drops. That small signal is what lets it keep improving.

## Check yourself

1. The real price is 70 and the network says 64. What is the squared error?
2. Two networks both say a customer will leave, one with 55% and one with 95%. The customer stays. Which network gets the bigger loss?
3. You are predicting tomorrow's temperature. Which loss would you pick?

Next: [What is backpropagation?](02_backpropagation.md)

## If you want more

- [But what is a neural network?](https://www.youtube.com/watch?v=aircAruvnKk) by 3Blue1Brown
- [Gradient descent, how neural networks learn](https://www.youtube.com/watch?v=IHZwWFHWa-w) by 3Blue1Brown
