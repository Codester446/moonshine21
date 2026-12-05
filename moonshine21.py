""" ----------------------------------------------------------------------
 Developer Name: Cody Baker | Codester446
 Source Code File Name: moonshine21.py
 Project: Moonshine21 - Distilled Blackjack Neural Network
 Description: An artifical neural network that plays traditional casino blackjack.
 --------------------------------------------------------------------- """

# ---------------
# Imports / Setup

import math
import os
import sys
# PyTorch is removed from this file so as to reduce the size of it. 
# The calculations are done without the libaray.
# For training however, PyTorch is used.

# ---------------
# Constants

ACTIONS = ["HIT", "STAND", "DOUBLE", "SPLIT"]
# Network shape (must match m21_train_basic.py, which trains and saves the weights)
NUM_INPUTS = 30
NUM_HIDDEN = 16
NUM_OUTPUTS = 4
# Weights live in the data folder. When running as a PyInstaller build, the
# data folder is unpacked next to the bundled files (sys._MEIPASS)
BASE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

# ---------------
# Global Variables

# The network's weights and biases, filled in by load_values()
# Weights are lists of rows (w[from][to]), biases are flat lists
# Stored in the same order the training script saves them
w1 = []
w2 = []
w3 = []
b1 = []
b2 = []
b3 = []

# ---------------
# Load Values

def load_values(filename):
    # Read every number in the file into a list of floats
    try:
        with open(filename) as file:
            data = []
            for d in file.read().split():
                data.append(float(d))
    except (OSError, ValueError):
        return False

    # Verify that the correct number of weights and biases were are in the file
    shapes = [(NUM_INPUTS, NUM_HIDDEN), (NUM_HIDDEN, NUM_HIDDEN), (NUM_HIDDEN, NUM_OUTPUTS),
              (NUM_HIDDEN,), (NUM_HIDDEN,), (NUM_OUTPUTS,)]
    expected = sum(math.prod(shape) for shape in shapes) # Should be 836
    if expected != len(data):
        return False

    # Slice the numbers into the weights and biases, in order
    global w1, w2, w3, b1, b2, b3
    pieces = []
    pos = 0
    for shape in shapes:
        count = math.prod(shape)
        flat = data[pos:pos + count]
        if len(shape) == 2:
            # Weight matrix: split the flat list into rows
            rows, cols = shape
            pieces.append([flat[r * cols:(r + 1) * cols] for r in range(rows)])
        else:
            # Bias vector: keep flat
            pieces.append(flat)
        pos += count
    w1, w2, w3, b1, b2, b3 = pieces

    return True


# ---------------
# Encoding
# Transform one scenario into the 30-slot input vector
# (same layout as encode_question in m21_train_basic.py)

def encode_question(kind, value, dealer):
    inputs = [0.0] * NUM_INPUTS

    # Soft
    if kind == "soft":
        inputs[value - 4] = 1.0
        inputs[18] = 1.0

    # Hard
    elif kind == "hard":
        inputs[value - 4] = 1.0

    # Pair
    elif kind == "pair":
        # A pair of aces counts as a soft 12
        if value == 11:
            inputs[8] = 1.0
            inputs[18] = 1.0
        else:
            inputs[value * 2 - 4] = 1.0
        inputs[19] = 1.0

    # Dealer's section of inputs starts at slot 20
    inputs[20 + (dealer - 2)] = 1.0

    return inputs

# ---------------
# Forward Propagation

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def layer(inputs, weights, biases):
    # Each input times its weight, summed per neuron, plus the neuron's bias,
    # then passed through the sigmoid function
    outputs = []
    for j in range(len(biases)):
        total = biases[j]
        for i in range(len(inputs)):
            total += inputs[i] * weights[i][j]
        outputs.append(sigmoid(total))
    return outputs

def forward_propagation(inputs):
    hidden1 = layer(inputs, w1, b1)
    hidden2 = layer(hidden1, w2, b2)
    return layer(hidden2, w3, b3)

# ---------------
# Get User Input

def get_input():
    # Run the user input cycle until quited or proper output
    # Collect and verify user input
    while True:
        try:
            user_input = input("--> ")

            # Check if user input is quit
            if user_input.upper() == "QUIT":
                return None # Exit the program

            int_input = []
            user_list = user_input.split()
            # Verify length is 3 or greater
            if len(user_list) < 3:
                print("Input length is invalid, please try again.")
                continue

            # Transform the input into ints
            for item in user_list:
                    integer = int(item)
                    int_input.append(integer)

            # Verify the ranges of the ints
            if any(n < 2 or n > 11 for n in int_input):
                print("Input range is invalid, please try again.\n")
                continue
            
            return int_input

        # Typed something that is not a number
        except ValueError:
            print("Input was invalid, please try again.\n")
        # No more input (early exit)
        except EOFError:
            return None

# ---------------
# Transform to Cards
def transform_to_cards(hand):
    # Set the hands of the player and dealer
    player = hand[:-1]
    dealer = hand[-1]

    # Determine the kind of hand the player has and set
    # their proper value

    # Pair
    if len(player) == 2 and player[0] == player[1]:
        kind = "pair"
        value = player[0]

    # Soft or Hard
    else:
        value = sum(player)
        aces = player.count(11)
        # If total over 21 and aces left, transform aces to 1s
        while value > 21 and aces > 0:
            value -= 10
            aces -= 1

        # Soft only if an accec is STILL counting as 11
        if aces > 0:
            kind = "soft"
        else:
            kind = "hard"

    # Package together as tuple
    cards = (kind, value, dealer)
    return cards

# ---------------
# Run Network & User Interface

def run_net():
    print("Please type the name of the file containing the weights you wish to use:")
    filename = input("Filename (with extention): ")
    # If the file is not found as typed, look for it in the data folder
    if not os.path.exists(filename):
        filename = os.path.join(DATA_DIR, filename)
    # Load the weights and biases
    if not load_values(filename):
        print(f"Error: could not load the weights and biases from the file {filename}")
        # Keep the window open so the error can be read before it closes
        try:
            input("Press Enter to close...")
        except EOFError:
            pass
        return 1

    # Quick Introduction with instructions
    print() # The console seems to ignore leading \n
    print("Welcome to Moonshine21! Give it a hand and see what the next best move is!\n")
    print("Please enter the card values in order of:\n--> <Player Card 1> <Player Card 2> <Player Card ...> <Dealer Card Shown>\nUsing spaces to separate the player's given cards where aces are typed as 11 and facecards are 10.\nTo quit type 'quit'.\n")
    
    # Keep doing until the user quits
    while True:
        # Get the user input and if user quit, exit the program
        hand = get_input()
        if hand is None:
            return 0

        # Transform the cards
        kind, value, dealer = transform_to_cards(hand)

        # Check for a bust
        if value > 21:
            print(f"BUST! Your value is {value}.\n")
            continue

        # Check for blackjack
        if value == 21:
            print(f"BLACKJACK!! (Hopefully the dealer doesn't also have that!)")

        # Run the neural net
        inputs = encode_question(kind, value, dealer)
        output = forward_propagation(inputs)

        # Get the next move
        largest_slot = output.index(max(output))
        next_move = ACTIONS[largest_slot]

        # Double fallback: cannot double hand if there are more than two cards
        if len(hand) > 3 and next_move == "DOUBLE":
            if kind == "soft" and value == 18:
                next_move = "STAND"
            else:
                next_move = "HIT"

        # Print the next move
        print(f"Recommended move: {next_move}!\n")
        for name, score in zip(ACTIONS, output):
            print(f"{name:<6} {score:.3f} ")
        print()

# ---------------
# Main

if __name__ == "__main__":
    sys.exit(run_net())