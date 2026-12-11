# NLP: routing retail-banking customer messages

Classify a customer's message into one of 77 intents, and decide when to hand it to a person.

**Data:** [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets) (Casanueva et al., 2020, CC BY 4.0): about 10,000 training and 3,080 test messages in English.

## Approach

- TF-IDF on word uni/bi-grams and character 3-5-grams.
- Four classifiers compared with 5-fold cross-validation on the training set.
- A confidence threshold chosen on out-of-fold training predictions (target: 97% accuracy on automated messages).
- Test set used once, for the final model.

## Results

| Model | CV accuracy | CV macro-F1 |
|---|---|---|
| Linear SVM | 0.900 | 0.898 |
| Logistic regression | 0.898 | 0.897 |
| Naive Bayes | 0.876 | 0.871 |
| Random forest | 0.860 | 0.857 |

Logistic regression was selected: it is level with the SVM and returns probabilities. On the test set it reaches **91.3% accuracy** (macro-F1 0.914).

With a 0.62 threshold, **83% of messages are routed automatically at 97.7% accuracy**. The other 17%, where accuracy would be only 60%, go to an agent.

![Triage trade-off](results/triage_tradeoff.png)

Most errors are between near-duplicate intents, such as *unable to verify identity* and *why verify identity* ([top confusions](results/top_confusions.csv)). See also the [most characteristic terms per intent](results/top_terms_by_intent.csv).

## Limitations

- Short, single-intent English messages; real inboxes are noisier.
- No comparison with transformer models yet.

## Run it

```bash
pip install -r requirements.txt
python download_data.py
python analysis.py
```
