# Animal Sketch Classifier

A Processing Java sketch that learns from hand-drawn examples and classifies a new drawing as a **cat**, **dog**, **giraffe**, or **neither**. It includes a browser demo that runs the exported trained model with **Guess** and **Clear** controls.

This is a learning project built with AI-assisted coding. The neural network and drawing interface are implemented directly in Processing Java mode, without a machine-learning library.

## Try the interactive demo

After GitHub Pages is enabled for this repository, open the [Animal Sketch Classifier demo](https://alexanderyankov24.github.io/animal-sketch-classifier/). Draw with a mouse, finger, or stylus, then choose **Guess**. **Clear** resets the canvas. The browser page uses the saved weights in [`model.json`](model.json); it does not train on visitor drawings.

## How the network works

The network has **three layers total**: an input layer, one hidden layer, and an output layer. Its shape is **784 → 64 → 4**.

1. The 640 × 360 drawing is resized to 28 × 28 grayscale pixels. Each pixel becomes one input value: white is near 0 and black is near 1.
2. The 784 input values connect to 64 hidden units. Each unit computes a weighted sum plus a bias, then applies the sigmoid function.
3. The 64 hidden activations connect to four output units—Cat, Dog, Giraffe, and Neither. Each output also applies sigmoid. The sketch selects the class with the largest output score.

The model stores two learned weight matrices (`64 × 784` and `4 × 64`) and a bias for every hidden and output unit. Weights and biases start at random values between -1 and 1. The learning rate is 0.1.

### Training

Each drawing saved with a class button becomes a 784-value input and a four-value one-hot target. When **Train Network** is clicked, the sketch makes 5,000 stochastic updates: it repeatedly picks a saved example at random, runs it through the network, compares the output with its target, and updates weights and biases.

The saved model currently contains **41 examples**: 10 cats, 10 dogs, 11 giraffes, and 10 neither drawings. It has **5,000 training updates**. A direct inference check reproduced the saved labels for all 41 examples; this is training-set performance, not a measurement on unseen drawings.

### Technical limitation

The output units are independent sigmoid scores, not a softmax probability distribution. The percentage shown beside a prediction is the winning raw sigmoid score, not a calibrated probability. The current hidden-layer error calculation also uses the output weights after they have already been updated and uses raw output errors in that calculation. This differs from the standard backpropagation delta calculation, so the training routine is a prototype rather than a reference implementation.

## Screenshots

These Processing screenshots show representative predictions from the saved run. Each one also shows 41 saved examples, 5,000 training updates, and the auto-save status.

<p>
  <img src="screenshots/cat-example.png" width="320" alt="Cat drawing classified as Cat with a 90.9 percent raw score">
  <img src="screenshots/dog-example.png" width="320" alt="Dog drawing classified as Dog with a 94.0 percent raw score">
  <img src="screenshots/giraffe-example.png" width="320" alt="Giraffe drawing classified as Giraffe with a 99.3 percent raw score">
</p>
<p>
  <img src="screenshots/neither-example-1.png" width="320" alt="Abstract drawing classified as Neither">
  <img src="screenshots/neither-example-2.png" width="320" alt="Abstract drawing classified as Neither">
  <img src="screenshots/neither-example-3.png" width="320" alt="Abstract drawing classified as Neither">
</p>

## Run the Processing sketch

1. Install [Processing](https://processing.org/download/) with Java mode.
2. Open `animal-sketch-classifier.pde`. Keep `NeuralNetwork.pde`, `Sample.pde`, and the `data/` folder beside it in the same sketch folder.
3. Click **Run**.
4. Draw an example, click its **Save** button, and repeat for the classes you want to teach.
5. Click **Train Network** to run another 5,000 updates. Draw a new sketch and click **Guess**.

## Persistent data

The sketch automatically loads and saves `data/animal_sketch_classifier.bin` in its sketch folder. A **Save** button immediately writes the new labeled example. **Train Network** writes the updated weights and training-update count when training finishes. Close and reopen Processing to continue with the same examples and model.

Keep the `data/` folder with the sketch when moving or backing it up. To intentionally start over, close the sketch and delete `data/animal_sketch_classifier.bin`. The next run will create a fresh model. The Processing status line reports whether data was loaded or auto-saved.

## Browser demo implementation

`index.html` uses the same 28 × 28 pixel inputs, sigmoid activations, weight matrices, and highest-score selection as the Processing sketch. The exported model and labeled examples are in `model.json` and `training_examples.json`. GitHub Pages can publish this root folder directly. The browser demo has no training controls and does not send drawings anywhere.

## Project files

- `animal-sketch-classifier.pde` — drawing interface, preprocessing, training, prediction, and persistence.
- `NeuralNetwork.pde` — network initialization, feedforward calculation, and training updates.
- `Sample.pde` — one training input and its target label.
- `data/animal_sketch_classifier.bin` — Processing's saved examples, weights, and update count.
- `index.html` — interactive browser demo.
- `model.json` — exported network architecture, weights, biases, and training metadata.
- `training_examples.json` — exported labeled pixel examples.
- `drawing-reference.svg` — practice drawing reference; not part of the trained dataset.
