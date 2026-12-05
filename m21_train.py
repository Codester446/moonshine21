""" ----------------------------------------------------------------------
 Developer Name: Cody Baker | Codester446
 Source Code File Name: m21_train.py
 Project: Moonshine21 - Distilled Blackjack Neural Network
 Description: Neural network training for Moonshine21 blackjack ANN using
              distillation from a teacher LLM.
 --------------------------------------------------------------------- """

# ---------------
# Imports / Setup

import os
import json
import time
import torch
from basic_strategy import HARD, SOFT, PAIRS, DEALER_UPCARDS, TABLE_RULES
from teacher import conn, WORD_TO_CODE, TEACHER_MODEL, MAX_TRIES, TEACHER_FILE, DATA_DIR

# ---------------
# Constants

NUM_INPUTS = 30
NUM_HIDDEN = 16
NUM_OUTPUTS = 4
EPOCHS = 1000
LEARNING_RATE = 0.5
CODE_TO_INDEX = {"H": 0, "S": 1, "D": 2, "Ds": 2, "P": 3}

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
# Teacher
# Functions realted to teacher LLM

# Describe the current hand in words
def describe_hand(kind, value):
    # Soft or hard
    if kind == "hard":
        return f"a hard {value}"
    if kind == "soft":
        return f"a soft {value}"
    
    # If the kind is a pair (special cases for aces and face/10 cards)
    if value == 11:
        return f"a pair of aces"
    if value == 10:
        return f"a pair of 10-value cards"
    return f"a pair of {value}s"

# Build the message to send to the teacher LLM
def build_message(kind, value, dealer):
    # System instructions: same for each question
    system = (
        "You are a blackjack basic strategy expert helping a student learn to play basic strategy blackjack.\n"
        "The table rules for this game are:\n"
        f"{TABLE_RULES}\n"
        "Answer with exactly one word: HIT, STAND, DOUBLE, or SPLIT."
        " Do not explain your answer to me."
    )

    # Dealer card ace check
    if dealer == 11:
        dealer_card = "ace"
    else:
        dealer_card = str(dealer)

    # All of the possible segments of text for the prompt
    splitting = f" Your options are HIT, STAND, SPLIT, or DOUBLE."
    no_splitting = f" Your options are HIT, STAND, or DOUBLE."
    current_hand = f" You currently have {describe_hand(kind, value)}."
    dealer_hand = f" The dealer shows {dealer_card}."
    correct_play = f" What is the correct play?"

    # The situation: different for each question
    if kind == "pair":
        situation = (current_hand + dealer_hand + splitting + correct_play)
    else:
        situation = (current_hand + dealer_hand + no_splitting + correct_play)
    

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": situation}
    ]

# Ask the teacher LLM one situation
def question_teacher(message):
    # Set up the connection, ask the teacher, and get the response
    response = conn.chat.completions.create(
        model = TEACHER_MODEL,
        messages = message
    )

    # Get the first answer from the model's response
    needed_response = response.choices[0].message.content

    # Clean up the first word into a standard
    word = needed_response.strip().strip(".!*").upper()

    # If the word is found in the code, return it
    if word in WORD_TO_CODE:
        return WORD_TO_CODE[word]
    # Otherwise return nothing (yet inform the user)
    print(f" Reply from model is not usable: {message[1]['content']!r}\nReply: {needed_response!r}")
    return None

# Get teacher input from prompting
# WARNING! This can take a long time! This is asking the teacher LLM
# to answer all of the provided questions. It will save to teacher_answers.json
def teacher_input():
    # Where the answers will be stored (make the data folder if it is not there yet)
    answers = {}
    os.makedirs(DATA_DIR, exist_ok=True)

    start = time.time()

    # Prompt the teacher will all of the possible blackjack states
    states = allStates()
    for i, (kind, value, dealer) in enumerate(states):
        # JSON keys must be strings, convert to such
        key = f"{kind},{value},{dealer}"
        # If the exact key is already there, skip asking it the same questions
        if key in answers:
            continue
        
        # Ask the question at most 3 times
        code = None
        tries = 0
        while code is None and tries < MAX_TRIES:
            code = question_teacher(build_message(kind, value, dealer))
            tries += 1

        # If the teacher did not provide a response, skip the question and move on
        # Make sure to enform the user/trainer
        if code is None:
            print(f"[{i+1}/{len(states)}] {key}: no usable answer, question skipped.")
            continue

        # Dump the results into the .json file
        answers[key] = code
        with open(TEACHER_FILE, "w") as f:
            json.dump(answers, f, indent = 2)

        # Progress update every 20 questions
        if (i + 1) % 5 == 0 or (i + 1) == len(states):
            print(f"{i + 1}/{len(states)} questions asked.")
    
    elapsed = time.time() - start

    # It took 5429.5348353385925 seconds (1.508 hours) to prompt and gather teacher LLM answers using Qwen3:14b and a Lenovo Legion Pro 7.
    # All of the findings are listend in the README
    print(f"Done: {len(answers)}/{len(states)} questions answered.")
    print(f"It took {elapsed} seconds to prompt and gather teacher LLM answers.")
    print("<-- Gathering data from the LLM is completed -->")


# Load teacher LLM answers
def load_teacher_answers():
    with open(TEACHER_FILE) as f:
        teacher_answers = json.load(f)

    return teacher_answers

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

# The correct answer for one situation based on teacher LLM's answers
def expected_result(teacher_answers, kind, value, dealer):
    key = f"{kind},{value},{dealer}"
    return teacher_answers.get(key)

# Build the truth table based on teacher LLM's answers
def build_truth_table(teacher_answers):
    table = []
    for kind, value, dealer in allStates():
        pre_target = expected_result(teacher_answers, kind, value, dealer)
        if pre_target is None:
            continue
        inputs = encode_question(kind, value, dealer)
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
    # Ask the trainer if they want to gather new data from the teacher LLM
    print("Would you like to gather new data from the teacher LLM (THIS TAKES A WHILE)?")
    run_teacher = input("(Y/N): ")
    run_teacher = run_teacher.upper()
    # If the result is not decernable, assume no
    if run_teacher == "Y":
        print()
        print("<-- Gathering new data from teacher LLM -->")
        teacher_input()

    print()
    print("<-- Training on teacher LLM answers -->")

    # Load teacher_answers.json (and ensure it is even there)
    if not os.path.exists(TEACHER_FILE):
        print(f"{TEACHER_FILE} is missing. Please move the file into the data folder or run the gathering data process.")
        exit()

    # Add randomness to the program (PyTorch seeds automatically)
    # Assign the weights initial random starter values at each position, range -1 to 1
    with torch.no_grad():
        for p in parameters:
            p.uniform_(-1, 1)

    # Build the truth table
    teacher_answers = load_teacher_answers()
    truth_table = build_truth_table(teacher_answers)

    # Begin training
    for epoch in range(EPOCHS):
        # Error accumulator for finding the mean squared error after each pass
        error = 0.0
        for inputs, target in truth_table:
            output = forwardPropagation(inputs)
            error += backwardPropagation(inputs, target, output)

        # Check the accuracy of the algorithm
        # If the number of correct is the same number in the table,
        # then 100% accuracy is reached (according to the teacher LLM)
        # On average, it only takes the full 10,000 epochs to train
        correct = accurate(truth_table)
        if correct == len(truth_table):
            print(f"Early break @ {epoch + 1} epochs!")
            break

    # Once training is complete, save weights and biases to a file 
    filename = os.path.join(DATA_DIR, "m21_distilled_weights.txt")
    saveWeights(filename)
    acc_calc = round(100 * correct / len(truth_table), 2)
    # With Qwen3:14b as the teacher, Moonshine21 never reaches 100% accuracy 
    # according to thier teacher (on average 95%)
    # All of the findings are listend in the README
    print(f"The trained neural network has {acc_calc}% accuracy according to the teacher LLM.")
    print(f"Training has been completed and the weights and biases are stored in {filename}.")

# ---------------
# Main

if __name__ == "__main__":
    training()