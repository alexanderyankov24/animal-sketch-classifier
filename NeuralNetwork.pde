// --- NEURAL NETWORK CLASS ---
class NeuralNetwork {
  int inputNodes, hiddenNodes, outputNodes;
  float[][] weights_ih, weights_ho; // Weight Matrices!
  float[] bias_h, bias_o;
  float learningRate = 0.1;

  NeuralNetwork(int input, int hidden, int output) {
    inputNodes = input; hiddenNodes = hidden; outputNodes = output;
    
    weights_ih = new float[hiddenNodes][inputNodes];
    weights_ho = new float[outputNodes][hiddenNodes];
    bias_h = new float[hiddenNodes];
    bias_o = new float[outputNodes];
    
    // Initialize matrices with random weights between -1 and 1
    for (int i=0; i<hiddenNodes; i++) {
      bias_h[i] = random(-1, 1);
      for (int j=0; j<inputNodes; j++) weights_ih[i][j] = random(-1, 1);
    }
    for (int i=0; i<outputNodes; i++) {
      bias_o[i] = random(-1, 1);
      for (int j=0; j<hiddenNodes; j++) weights_ho[i][j] = random(-1, 1);
    }
  }

  // Sigmoid activation function squishes numbers between 0 and 1
  float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }
  float dsigmoid(float y) { return y * (1.0 - y); } // Derivative for learning

  float[] feedforward(float[] input) {
    // Calculate Hidden layer
    float[] hidden = new float[hiddenNodes];
    for (int i=0; i<hiddenNodes; i++) {
      float sum = 0;
      for (int j=0; j<inputNodes; j++) sum += weights_ih[i][j] * input[j];
      hidden[i] = sigmoid(sum + bias_h[i]);
    }
    // Calculate Output layer
    float[] output = new float[outputNodes];
    for (int i=0; i<outputNodes; i++) {
      float sum = 0;
      for (int j=0; j<hiddenNodes; j++) sum += weights_ho[i][j] * hidden[j];
      output[i] = sigmoid(sum + bias_o[i]);
    }
    return output;
  }

  void train(float[] input, float[] target) {
    // 1. Feedforward (same as above, but we need the hidden array for math)
    float[] hidden = new float[hiddenNodes];
    for (int i=0; i<hiddenNodes; i++) {
      float sum = 0;
      for (int j=0; j<inputNodes; j++) sum += weights_ih[i][j] * input[j];
      hidden[i] = sigmoid(sum + bias_h[i]);
    }
    float[] outputs = new float[outputNodes];
    for (int i=0; i<outputNodes; i++) {
      float sum = 0;
      for (int j=0; j<hiddenNodes; j++) sum += weights_ho[i][j] * hidden[j];
      outputs[i] = sigmoid(sum + bias_o[i]);
    }

    // 2. Calculate Output Errors (Target - Guess)
    float[] outputErrors = new float[outputNodes];
    for (int i = 0; i < outputNodes; i++) {
      outputErrors[i] = target[i] - outputs[i];
    }

    // 3. Tweak Hidden-to-Output Weights (Gradient Descent)
    for (int i = 0; i < outputNodes; i++) {
      float gradient = outputErrors[i] * dsigmoid(outputs[i]) * learningRate;
      bias_o[i] += gradient;
      for (int j = 0; j < hiddenNodes; j++) {
        weights_ho[i][j] += gradient * hidden[j];
      }
    }

    // 4. Calculate Hidden Errors (Pass the blame backwards)
    float[] hiddenErrors = new float[hiddenNodes];
    for (int i = 0; i < hiddenNodes; i++) {
      float sum = 0;
      for (int j = 0; j < outputNodes; j++) {
        sum += weights_ho[j][i] * outputErrors[j];
      }
      hiddenErrors[i] = sum;
    }

    // 5. Tweak Input-to-Hidden Weights
    for (int i = 0; i < hiddenNodes; i++) {
      float gradient = hiddenErrors[i] * dsigmoid(hidden[i]) * learningRate;
      bias_h[i] += gradient;
      for (int j = 0; j < inputNodes; j++) {
        weights_ih[i][j] += gradient * input[j];
      }
    }
  }
}
