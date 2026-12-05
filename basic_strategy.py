""" ----------------------------------------------------------------------
 Developer Name: Cody Baker | Codester446
 Source Code File Name: basic_strategy.py
 Project: Moonshine21 - Distilled Blackjack Neural Network
 Description: Ground-truth blackjack basic strategy and table rules.
 --------------------------------------------------------------------- """

# ---------------
# Legend
# H  = Hit
# S  = Stand
# D  = Double if allowed, otherwise Hit
# Ds = Double if allowed, otherwise Stand
# P  = Split
#
# Columns are the dealer's upcard: 2 3 4 5 6 7 8 9 10 A
# (A is stored as 11 everywhere in code)
DEALER_UPCARDS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

# ---------------
# Table Rules / Teacher's Prompt
# The rules this chart assumes. The teacher's prompt includes this text,
# so the teacher answers for the same game the chart was built for.
TABLE_RULES = """\
- 4 to 8 decks
- Dealer stands on soft 17
- Player may double on any first two cards
- Player may double after splitting
- No surrender"""


# ---------------
# Hard Totals (no ace counted as 11)
#            2    3    4    5    6    7    8    9    10   A
HARD = {
    4:  ["H", "H", "H", "H", "H", "H", "H", "H", "H", "H"],
    5:  ["H", "H", "H", "H", "H", "H", "H", "H", "H", "H"],
    6:  ["H", "H", "H", "H", "H", "H", "H", "H", "H", "H"],
    7:  ["H", "H", "H", "H", "H", "H", "H", "H", "H", "H"],
    8:  ["H", "H", "H", "H", "H", "H", "H", "H", "H", "H"],
    9:  ["H", "D", "D", "D", "D", "H", "H", "H", "H", "H"],
    10: ["D", "D", "D", "D", "D", "D", "D", "D", "H", "H"],
    11: ["D", "D", "D", "D", "D", "D", "D", "D", "D", "H"],
    12: ["H", "H", "S", "S", "S", "H", "H", "H", "H", "H"],
    13: ["S", "S", "S", "S", "S", "H", "H", "H", "H", "H"],
    14: ["S", "S", "S", "S", "S", "H", "H", "H", "H", "H"],
    15: ["S", "S", "S", "S", "S", "H", "H", "H", "H", "H"],
    16: ["S", "S", "S", "S", "S", "H", "H", "H", "H", "H"],   
    17: ["S", "S", "S", "S", "S", "S", "S", "S", "S", "S"],
    18: ["S", "S", "S", "S", "S", "S", "S", "S", "S", "S"],
    19: ["S", "S", "S", "S", "S", "S", "S", "S", "S", "S"],
    20: ["S", "S", "S", "S", "S", "S", "S", "S", "S", "S"],
    21: ["S", "S", "S", "S", "S", "S", "S", "S", "S", "S"],
}

# ---------------
# Soft Totals (an ace counted as 11)
#            2     3     4     5     6     7    8    9    10   A
SOFT = {
    12: ["H",  "H",  "H",  "H",  "H",  "H", "H", "H", "H", "H"],   
    13: ["H",  "H",  "H",  "D",  "D",  "H", "H", "H", "H", "H"],   
    14: ["H",  "H",  "H",  "D",  "D",  "H", "H", "H", "H", "H"],   
    15: ["H",  "H",  "D",  "D",  "D",  "H", "H", "H", "H", "H"],   
    16: ["H",  "H",  "D",  "D",  "D",  "H", "H", "H", "H", "H"],   
    17: ["H",  "D",  "D",  "D",  "D",  "H", "H", "H", "H", "H"],   
    18: ["S",  "Ds", "Ds", "Ds", "Ds", "S", "S", "H", "H", "H"],   
    19: ["S",  "S",  "S",  "S",  "S",  "S", "S", "S", "S", "S"],   
    20: ["S",  "S",  "S",  "S",  "S",  "S", "S", "S", "S", "S"],
    21: ["S",  "S",  "S",  "S",  "S",  "S", "S", "S", "S", "S"],
}

# ---------------
# Pairs (key = the card's value, A = 11; double after split is allowed)
#            2    3    4    5    6    7    8    9    10   A
PAIRS = {
    2:  ["P", "P", "P", "P", "P", "P", "H", "H", "H", "H"],
    3:  ["P", "P", "P", "P", "P", "P", "H", "H", "H", "H"],
    4:  ["H", "H", "H", "P", "P", "H", "H", "H", "H", "H"],
    5:  ["D", "D", "D", "D", "D", "D", "D", "D", "H", "H"],
    6:  ["P", "P", "P", "P", "P", "H", "H", "H", "H", "H"],
    7:  ["P", "P", "P", "P", "P", "P", "H", "H", "H", "H"],
    8:  ["P", "P", "P", "P", "P", "P", "P", "P", "P", "P"],
    9:  ["P", "P", "P", "P", "P", "S", "P", "P", "S", "S"],
    10: ["S", "S", "S", "S", "S", "S", "S", "S", "S", "S"],
    11: ["P", "P", "P", "P", "P", "P", "P", "P", "P", "P"],
}


# ---------------
# Lookup
# kind is "hard", "soft", or "pair"; value is the total (or the pair's card value); dealer is 2-11.
# Returns the chart code exactly as written above (H, S, D, Ds, P).
def lookup(kind, value, dealer):
    tables = {"hard": HARD, "soft": SOFT, "pair": PAIRS}
    return tables[kind][value][DEALER_UPCARDS.index(dealer)]