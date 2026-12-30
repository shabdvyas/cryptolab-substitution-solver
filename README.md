# Substitution Cipher Solver

![Python](https://img.shields.io/badge/Python-3.x-blue.svg)

Solve substitution ciphers with simulated annealing over key swaps scored by English letter statistics.

> Educational project: classical/toy cryptography for learning only, not for protecting real data.

## Features

- Unigram+bigram language model trained on a built-in English corpus
- Simulated annealing that accepts worse swaps early to escape local optima
- Cooling schedule with restarts and a hill-climbing polish
- Demo reporting recovered text and letter accuracy without the key
- Standard library only, no dependencies
- Built-in demo with self-checks, no user input required

## How to run

```bash
python3 cryptolab_substitution_solver.py
```

## Author

Shabd Vyas — AI Engineer

- Website: https://shabdvyas.in
- LinkedIn: https://www.linkedin.com/in/shabdvyas
