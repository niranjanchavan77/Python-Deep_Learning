import numpy as np

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN , Dense

# step 1 : load the data
train_sentences = [
    "food was good",
    "food was bad",
    "food was excellent",
    "food was terrible",
    "service was good",
    "service was bad",
    "service was excellent",
    "service was terrible",
    "ambience was good",
    "ambience was bad",
    "ambience was excellent",
    "ambience was terrible"
]

train_labels = [
    1,
    0,
    1,
    0,
    1,
    0,
    1,
    0,
    1,
    0,
    1,
    0

]

# step 2 : tokanisation

tokenizer = Tokenizer(oov_token = "<OOV>")

tokenizer.fit_on_texts(train_sentences)

# step 3 : Convert train data into sequence

train_sequence = tokenizer.texts_to_sequences(train_sentences)

print("trian sequence : ")

for sentance, sequance in zip(train_sentences,train_sequence):
    print(sentance , "->",sequance)

# step 4 : applay padding

max_length = 4

X_train = pad_sequences(
    train_sequence,
    maxlen = max_length,
    padding = "pre"
)

Y_train = np.array(train_labels)

print("padded training data")
print(X_train)

print(" training label")
print(Y_train)

# step 5 : calculate vocabulary size

vocab_size = len(tokenizer.word_index) + 1

print("vocan size",vocab_size)

# step 6 : biuld RNN model

model = Sequential()

model.add(
    Embedding(
        input_dim = vocab_size,
        output_dim = 8,
        input_length=max_length
    )
)


model.add(
    SimpleRNN(
        units = 8,
        activation = "tanh"
    )
)

model.add(
    Dense(
        units = 1,
        activation = "sigmoid"
    )
)

# step 7 :

model.compile(
    optimizer = "adam",
    loss = "binary_crossentropy",
    metrics = ["accuracy"]
)

# step 8 : display model

model.build (input_shape = (None, max_length))

print("model architectur")
model.summary()

# step 9 : train model

history = model.fit(
    X_train,
    Y_train,
    epochs = 100,
    verbose = 1
)

print("model training completed")

# step 10 : create unseen data

test_sentances = [
    "service was amaizing",
    "service was horrible",
    "experiance was excellent",
    "experiance was terrible"

]

# step 11 : convert text to sequence

test_sequences = tokenizer.texts_to_sequences(test_sentances)

X_test = pad_sequences(
    test_sequences,
    maxlen = max_length,
    padding = "pre"
)

# step 12 : predict the sentiment

for text,sequance , padded in zip(test_sentances, test_sequences, X_test):
    input_data = np.array([padded])

    prediction = model.predict(input_data,verbose = 0)

    probability = float(prediction [0][0])

    print("sentences : ",text)
    print("Sequence : ",sequance)
    print("padding sequance : ",padded)
    print("prediction : ",probability)

    if probability >= 0.5:
        print("sentiment : positive")
    else:
        print("sentiment : negative")