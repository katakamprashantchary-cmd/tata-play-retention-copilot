from features import build_features

subscriber_ids = ["TP01119", "TP01122", "TP01077"]

features = build_features(subscriber_ids)

print(features)
print("\nShape:", features.shape)
