# Animal Sketch Classifier

A small neural network experiment built in Processing. Draw a simple image and train a one-hidden-layer network to choose among **cat**, **dog**, **giraffe**, and **neither**.

This is a learning project: the network’s forward pass and backpropagation updates are implemented directly in Processing Java mode, without a machine-learning library. The project was developed with AI-assisted coding.

## What it does

- Lets you draw in a 640 × 360 canvas with a mouse.
- Resizes each drawing to 28 × 28 grayscale pixels (784 input values).
- Lets you label drawings as cat, dog, giraffe, or neither.
- Trains a 784 → 64 → 4 fully connected network using sigmoid activations and a learning rate of 0.1.
- Runs 5,000 randomly selected training updates when **Train Network** is clicked.
- Shows the class with the highest output score when **Guess** is clicked.

```mermaid
flowchart LR
    A[Mouse drawing] --> B[28 × 28 grayscale pixels]
    B --> C[784 input values]
    C --> D[64 sigmoid hidden units]
    D --> E[4 sigmoid output scores]
    F[User labels drawings] --> G[In-memory examples]
    G --> H[Backpropagation updates]
    H --> D
    E --> I[Highest-scoring label]
```

## Practice drawing reference

[Dog and giraffe sketch guide](drawing-reference.svg). These are practice references created for this project; they are not drawings recovered from a previous training run.
## Run it

1. Install [Processing](https://processing.org/download/) with Java mode.
2. Open `animal-sketch-classifier.pde` in Processing. Keep the other two `.pde` files in the same repository sketch folder; Processing loads them as additional tabs.
3. Click **Run**.
4. Draw an example, click its **Save** button, and repeat for several examples in each class.
5. Click **Train Network**, then draw another example and click **Guess**.

The sketch starts with randomly initialized weights. It needs labeled examples and training before its guesses can be useful. Each run starts over: examples and learned weights are held in memory and are not saved to disk.

## Controls

| Button | Action |
| --- | --- |
| Clear | Erases the current drawing |
| Guess | Evaluates the current drawing and displays the highest-scoring class |
| Save: Cat / Dog / Giraffe / Neither | Adds the current drawing and selected label to the in-memory training set |
| Train Network | Performs 5,000 training updates using randomly selected saved examples |

## Implementation notes

The network stores input-to-hidden and hidden-to-output weight matrices plus biases. `feedforward()` calculates sigmoid activations. `train()` computes output errors, propagates error to the hidden layer, and updates weights and biases with a fixed learning rate.

The four output units use independent sigmoid activations. The displayed percentage is the winning unit’s raw score multiplied by 100; it is **not** a calibrated probability. The model is a small demonstration, not a benchmarked image classifier. Its accuracy depends on the examples collected during the current run, and the implementation has not been evaluated on a held-out dataset.

## Project files

- `animal-sketch-classifier.pde` — drawing interface, pixel preprocessing, sample collection, training loop, and predictions.
- `NeuralNetwork.pde` — network initialization, feedforward calculation, and training updates.
- `Sample.pde` — container for one input vector and its target label.

## Possible next steps

- Save and reload labeled examples and trained weights.
- Add a way to inspect the number of examples in each class.
- Evaluate accuracy on drawings that were not used for training.
- Make training data and model settings configurable.

## Project status

A compact prototype created to explore how a neural network can learn from labeled pixel data. It is best viewed as an educational experiment rather than a production-ready classifier.


