import numpy as np
import pandas as pd
data = np.load('sign_data.npy', allow_pickle=True).item()

selected_data = {}
for label in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    if data[label] != []:
        selected_data[label] = data[label]

def structure_data(collection):
    coll= []
    for label in selected_data.keys():
        labelled_data = collection[label]
        for i in labelled_data:
            j = np.append(i, label)
            coll.append(j)
    return np.array(coll)

info = structure_data(selected_data)
df = pd.DataFrame(info, columns=[str(i) for i in range(64)])

print(df.to_string())

print(df['63'].value_counts())

# df.to_csv('test_sign language.csv')






