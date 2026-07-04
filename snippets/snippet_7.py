# Keras: LSTM con activación recurrente leaky
model.add(LSTM(128, recurrent_activation='leaky_relu', activation='tanh'))