final int CANVAS_W = 640;
final int CANVAS_H = 360;
final int DOWN_SIZE = 28; // Shrink to 28x28 for the Neural Network

PGraphics canvas;
NeuralNetwork nn;
ArrayList<Sample> trainingData = new ArrayList<Sample>();
String lastPrediction = "Draw & save data, then Train!";
int trainingIterations = 0;

void setup() {
  size(640, 430);
  canvas = createGraphics(CANVAS_W, CANVAS_H);
  canvas.beginDraw();
  canvas.background(255);
  canvas.endDraw();
  
  // 784 Inputs (28x28 pixels), 64 Hidden Nodes, 4 Outputs (Cat, Dog, Giraffe, Neither)
  nn = new NeuralNetwork(DOWN_SIZE * DOWN_SIZE, 64, 4);
}

void draw() {
  background(245);
  image(canvas, 0, 0);
  drawButtons();
  
  textAlign(RIGHT, BOTTOM);
  textSize(24);
  fill(30);
  text(lastPrediction, CANVAS_W - 10, CANVAS_H - 10);
  
  textAlign(LEFT, TOP);
  textSize(12);
  text("Data Saved: " + trainingData.size() + " | Training Epochs: " + trainingIterations, 10, CANVAS_H + 50);
}

void mouseDragged() {
  if (mouseY > CANVAS_H) return; // Don't draw over buttons
  canvas.beginDraw();
  canvas.stroke(0); // Black ink
  canvas.strokeWeight(12); // Thicker stroke works better when downscaling
  canvas.line(mouseX, mouseY, pmouseX, pmouseY);
  canvas.endDraw();
}

void mousePressed() {
  int y = CANVAS_H + 10;
  if (mouseInRect(10, y, 60, 30)) { clearCanvas(); }
  if (mouseInRect(80, y, 60, 30)) { guess(); }
  
  // Data gathering buttons
  if (mouseInRect(150, y, 80, 30)) { saveSample(0); } // Cat
  if (mouseInRect(240, y, 80, 30)) { saveSample(1); } // Dog
  if (mouseInRect(330, y, 80, 30)) { saveSample(2); } // Giraffe
  if (mouseInRect(420, y, 80, 30)) { saveSample(3); } // Neither
  
  // Train button
  if (mouseInRect(510, y, 100, 30)) { trainNetwork(); }
}

// Convert drawing into a 1D array of 784 float values (0 to 1)
float[] getPixelData() {
  PImage shrunk = canvas.get();
  shrunk.resize(DOWN_SIZE, DOWN_SIZE);
  shrunk.loadPixels();
  
  float[] inputs = new float[DOWN_SIZE * DOWN_SIZE];
  for (int i = 0; i < shrunk.pixels.length; i++) {
    // Convert color to brightness, invert so black = 1.0 and white = 0.0
    float bright = brightness(shrunk.pixels[i]);
    inputs[i] = map(bright, 255, 0, 0, 1); 
  }
  return inputs;
}

void saveSample(int labelIndex) {
  float[] inputs = getPixelData();
  float[] targets = new float[4];
  targets[labelIndex] = 1.0; // Set the correct animal's target to 1.0, others remain 0.0
  
  trainingData.add(new Sample(inputs, targets));
  String[] names = {"Cat", "Dog", "Giraffe", "Neither"};
  lastPrediction = "Saved as: " + names[labelIndex];
  clearCanvas();
}

void trainNetwork() {
  if (trainingData.size() == 0) {
    lastPrediction = "Add data before training!";
    return;
  }
  
  lastPrediction = "Training...";
  // Run 5000 random samples through backpropagation
  for (int i = 0; i < 5000; i++) {
    int r = int(random(trainingData.size()));
    Sample s = trainingData.get(r);
    nn.train(s.inputs, s.targets);
  }
  trainingIterations += 5000;
  lastPrediction = "Trained! Ready to guess.";
}

void guess() {
  float[] inputs = getPixelData();
  float[] outputs = nn.feedforward(inputs);
  
  int maxIndex = 0;
  for (int i = 1; i < outputs.length; i++) {
    if (outputs[i] > outputs[maxIndex]) maxIndex = i;
  }
  
  String[] names = {"Cat", "Dog", "Giraffe", "Neither"};
  lastPrediction = "Prediction: " + names[maxIndex] + " (" + nf(outputs[maxIndex]*100, 0, 1) + "%)";
}

void clearCanvas() {
  canvas.beginDraw();
  canvas.background(255);
  canvas.endDraw();
}

void drawButtons() {
  int y = CANVAS_H + 10;
  drawBtn(10, y, 60, 30, "Clear", color(200, 50, 50));
  drawBtn(80, y, 60, 30, "Guess", color(50, 200, 50));
  
  drawBtn(150, y, 80, 30, "Save: Cat", color(100, 150, 200));
  drawBtn(240, y, 80, 30, "Save: Dog", color(100, 150, 200));
  drawBtn(330, y, 80, 30, "Save: Giraffe", color(100, 150, 200));
  drawBtn(420, y, 80, 30, "Save: Neither", color(100, 100, 100));
  
  drawBtn(510, y, 100, 30, "Train Network", color(200, 150, 50));
}

void drawBtn(int x, int y, int w, int h, String label, color base) {
  fill(mouseInRect(x, y, w, h) ? brightness(base)+30 : base);
  noStroke(); rect(x, y, w, h, 4);
  fill(255); textAlign(CENTER, CENTER); textSize(12);
  text(label, x + w/2, y + h/2);
}

boolean mouseInRect(int x, int y, int w, int h) {
  return mouseX >= x && mouseX <= x + w && mouseY >= y && mouseY <= y + h;
}
