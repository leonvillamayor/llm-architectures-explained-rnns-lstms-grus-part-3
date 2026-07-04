# Keras: BatchNorm entre capas recurrentes, no entre timesteps
model.add(LSTM(128, return_sequences=True))
model.add(BatchNormalization())  # normaliza sobre (batch, time, features)
model.add(LSTM(64))