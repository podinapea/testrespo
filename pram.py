import numpy as np
import tensorflow as tf

def build_model():
    model = tf.keras.models.Sequential([
      tf.keras.layers.Dense(64, activation="tanh", input_shape=(1,)),
      tf.keras.layers.Dense(64, activation="tanh"),
      tf.keras.layers.Dense(1)
    ])
    
    model.compile(optimizer="adam",
                  loss="mse",
                  metrics=["mae"])
    return model

#define the data
x_train = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0]])
y_train = np.array([[1.0], [4.0], [9.0], [16.0], [25.0], [36.0], [49.0], [64.0]])

x_test = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0]])
y_test = np.array([[1.0], [4.0], [9.0], [16.0], [25.0], [36.0], [49.0], [64.0]])

def normalize(data):
    #build norm functiojn
    mean = np.mean(data)
    std = np.std(data)
    print(std)

    data = (data - mean) / std
    print(data)
    return data


#normalize values
x_train = normalize(x_train)
x_test = normalize(x_test)

#build model
model = build_model()

#train
model.fit(x_train, y_train, epochs=1)#2500)

#eval
model.evaluate(x_test, y_test)
numpred = np.array([[9]])
trypred = model.predict(numpred)
trypredan = np.array([[trypred]])
print(trypredan)
trypred_norm = normalize(trypred)
pred = model.predict(trypred_norm) * np.std(y_test) + np.mean(y_test)
accnum = 81
print(trypred)
print("model predicted with a margin of error:", model.predict((pred)) - accnum)

#save
model.save("prediction_model.h5")