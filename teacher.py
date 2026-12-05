""" ----------------------------------------------------------------------
 Developer Name: Cody Baker | Codester446
 Source Code File Name: teacher.py
 Project: Moonshine21 - Distilled Blackjack Neural Network
 Description: Constants for the teacher LLM.
 --------------------------------------------------------------------- """

import os
# OpenAI API layout, works with Ollama models
from openai import OpenAI

# Teacher model constants
# The only things that should be changed between models are in this upper section
TEACHER_MODEL = "qwen3:14b"
TEACHER_URL = "http://localhost:11434/v1"
API_KEY = "ollama"
# The maximum number of tries for the teacher LLM to answer each blackjack possibility
# if the answer is poor (3 is the best flexibility vs time)
MAX_TRIES = 3

# SHOULD NOT NEED TO CHANGE --------------------------------------------
WORD_TO_CODE = {"HIT": "H", "STAND": "S", "DOUBLE": "D", "SPLIT": "P"}
conn = OpenAI(base_url = TEACHER_URL, api_key = API_KEY)
# All generated files (teacher answers, weights) live in the data folder next to this script
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TEACHER_FILE = os.path.join(DATA_DIR, "teacher_answers.json")
