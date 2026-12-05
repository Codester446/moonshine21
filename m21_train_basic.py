""" ----------------------------------------------------------------------
 Developer Name: Cody Baker | Codester446
 Source Code File Name: m21_train_basic.py
 Project: Moonshine21 - Distilled Blackjack Neural Network
 Description: Neural network training for Moonshine21 blackjack ANN using
              the given basic_strategy.
 --------------------------------------------------------------------- """

# ---------------
# Imports / Setup

import os
import torch
from basic_strategy import lookup, HARD, SOFT, PAIRS, DEALER_UPCARDS

# ---------------
# Constants

NUM_INPUTS = 30
NUM_HIDDEN = 16
NUM_OUTPUTS = 4
EPOCHS = 1000
LEARNING_RATE = 0.5
CODE_TO_INDEX = {"H": 0, "S": 1, "D": 2, "Ds": 2, "P": 3}
# All generated files (weights) live in the data folder next to this script
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# ---------------
# Global Variables

# W1: input to hidden
# W2: hidden to hidden
# W3: hidden to output
# B1: bias for first layer
# B2: bias for second layer
# B3: bias for third layer
# requires_grad=True: tells PyTorch to handle gradient
w1 = torch.zeros(NUM_INPUTS, NUM_HIDDEN, requires_grad=True)
w2 = torch.zeros(NUM_HIDDEN, NUM_HIDDEN, requires_grad=True)
w3 = torch.zeros(NUM_HIDDEN, NUM_OUTPUTS, requires_grad=True)
b1 = torch.zeros(NUM_HIDDEN, requires_grad=True)
b2 = torch.zeros(NUM_HIDDEN, requires_grad=True)
b3 = torch.zeros(NUM_OUTPUTS, requires_grad=True)
parameters = [w1, w2, w3, b1, b2, b3]

# ---------------
# Encoding
# Transform one scenario into the 30-slot input vector
# These encodings can then be fed to Moonshine21 for training

def encode_question(kind, value, dealer):
    # Create an empty vector of input slots
    inputs = torch.zeros(NUM_INPUTS)

    # Soft
    if kind == "soft":
        # Set the flag for this value
        inputs[value - 4] = 1.0
        # Set the soft flag
        inputs[18] = 1.0

    # Hard
    elif kind == "hard":
        # Set the flag for this value
        inputs[value - 4] = 1.0

    # Pair
    elif kind == "pair":
        # If it is a pair of aces, make sure to mark as soft & set value
        if value == 11:
            # Set the value as 12 (11 + 1)
            inputs[8] = 1.0
            # Set the soft flag
            inputs[18] = 1.0
        else:
            # For a pair, you need to double the given pair's value
            # For example, (pair, 8, ...) is communicating there is a pair of 8s
            # so the total would be 16.
            inputs[value * 2 - 4] = 1.0
        # Set the pair flag
        inputs[19] = 1.0
    
    # Set the dealer's face up card
    # Dealer's section of inputs starts at slot 20
    inputs[20 + (dealer - 2)] = 1.0

    return inputs

def encode_expected_result(answer):
    # Hit
    if CODE_TO_INDEX[answer] == 0:
        expected_output = torch.tensor([1.0, 0.0, 0.0, 0.0])
    # Stand
    elif CODE_TO_INDEX[answer] == 1:
        expected_output = torch.tensor([0.0, 1.0, 0.0, 0.0])
    # Double
    elif CODE_TO_INDEX[answer] == 2:
        expected_output = torch.tensor([0.0, 0.0, 1.0, 0.0])
    # Split
    elif CODE_TO_INDEX[answer] == 3:
        expected_output = torch.tensor([0.0, 0.0, 0.0, 1.0])

    return expected_output

# ---------------
# Truth Table

# Every situation a player can be in: (kind, value, dealer)
# Loop over the strategy tables and build them
def allStates():
    # Soon to be table with all of the states
    states = []

    # Pair each kind's name with its table while looping
    for kind, table in [("hard", HARD), ("soft", SOFT), ("pair", PAIRS)]:
        for value in table:
            for dealer in DEALER_UPCARDS:
                states.append((kind, value, dealer))

    return states

# The correct answer for one situation
def expected_result(kind, value, dealer):
    answer = lookup(kind, value, dealer)
    return answer

# Build the truth table
def build_truth_table():
    table = []
    for kind, value, dealer in allStates():
        inputs = encode_question(kind, value, dealer)
        pre_target = expected_result(kind, value, dealer)
        target = encode_expected_result(pre_target)
        table.append((inputs, target))

    return table

# ---------------
# Propagation

# Forward
def forwardPropagation(inputs):
    # Input to Hidden 1
    # Each input times its weight, summed per neuron, plus the neuron's bias
    # Then pass through the sigmoid function to get each neuron's output
    hidden1 = torch.sigmoid(inputs @ w1 + b1)

    # Hidden 1 to Hidden 2
    hidden2 = torch.sigmoid(hidden1 @ w2 + b2)

    # Hidden 2 to Output
    total = hidden2 @ w3 + b3

    # Return the output unrounded because the back prop needs it to calculate the delta
    # The users will see a rounded version of this along with the raw value
    return torch.sigmoid(total)


# Backwards
def backwardPropagation(inputs, target, output):
    # Calculate the loss while summing them up
    loss = (0.5 * (target - output) ** 2).sum()

    # Autograd calculates every delta, filling in each parameter's .grad
    loss.backward()

    # Calculate the new value for every weight and bias
    # (no_grad so the update itself isn't tracked)
    with torch.no_grad():
        for p in parameters:
            p -= LEARNING_RATE * p.grad
            p.grad.zero_()

    # Squared error summed as returned value
    return ((target - output) * (target - output)).sum().item()

# ---------------
# Accuracy Calculation

def accurate(truth_table):
    correct = 0
    with torch.no_grad():
        for inputs, target in truth_table:
            output = forwardPropagation(inputs)
            # Check the accuracy of the output by comparing it to the target result
            if output.argmax() == target.argmax():
                correct += 1

    return correct

# ---------------
# Save Trained Weights and Biases

def saveWeights(filename):
    # Create a file and write to it with good precision (9 significant digits, like the C++)
    # FMT chains detach, flatten, and tolist together
    def fmt(values):
        return " ".join(f"{v:.9g}" for v in values.detach().flatten().tolist()) + " "

    # Make sure the folder for the file exists before writing
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w") as file:
        # Save the weights
        file.write(fmt(w1) + "\n")
        file.write(fmt(w2) + "\n")
        file.write(fmt(w3) + "\n")
        # Save the biases
        file.write(fmt(b1) + "\n")
        file.write(fmt(b2) + "\n")
        file.write(fmt(b3))

# ---------------
# Training

def training():
    # Add randomness to the program (PyTorch seeds automatically)
    # Assign the weights initial random starter values at each position, range -1 to 1
    with torch.no_grad():
        for p in parameters:
            p.uniform_(-1, 1)

    # Build the truth table
    truth_table = build_truth_table()

    # Begin training
    for epoch in range(EPOCHS):
        # Error accumulator for finding the mean squared error after each pass
        error = 0.0
        for inputs, target in truth_table:
            output = forwardPropagation(inputs)
            error += backwardPropagation(inputs, target, output)

        # Check the accuracy of the algorithm
        # If the number of correct is the same number in the table,
        # then 100% accuracy is reached (according to the truth table)
        # On average, it only takes about 44 epochs to train
        # All of the findings are listend in the README
        correct = accurate(truth_table)
        if correct == len(truth_table):
            print(f"Early break @ {epoch + 1} epochs!")
            break
        

    # Once training is complete, save weights and biases to a file 
    filename = os.path.join(DATA_DIR, "m21_weights.txt")
    saveWeights(filename)
    print(f"Training has been completed and the weights and biases are stored in {filename}")

# ---------------
# Main

if __name__ == "__main__":
    training()