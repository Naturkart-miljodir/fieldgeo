"""NiN chain: raw NiN 2.3 / 3.0 mapping data -> one-hot hovedtype training labels.

The chain the delivered fjell and lavland models were trained on, in three steps:
`harmonize` each source into one schema, `combine` them (applying expert
reviews), then `ml-dataset` (the training labels of a recipe).
"""
