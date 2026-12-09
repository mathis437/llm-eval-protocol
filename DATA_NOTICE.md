# Data notice

`data/dialogues.csv` is derived from **MultiWOZ 2.2** (first training shard, `dialogues_001.json`, plus `dialog_acts.json`), distributed in the MultiWOZ GitHub repository (github.com/budzianowski/multiwoz) under the MIT licence, copyright 2019 Paweł Budzianowski.

The transcripts are the corpus' own text, concatenated per dialogue. The `label` column is derived from its dialogue-act annotations as described in `scripts/build_dataset.py`.

If you use this data, please cite:

- Budzianowski et al., 2018. *MultiWOZ - A Large-Scale Multi-Domain Wizard-of-Oz Dataset for Task-Oriented Dialogue Modelling.* EMNLP 2018.
- Zang et al., 2020. *MultiWOZ 2.2: A Dialogue Dataset with Additional Annotation Corrections and State Tracking Baselines.* NLP4ConvAI 2020.

The dialogues are scripted, crowd-sourced conversations; they contain no real customer data.
