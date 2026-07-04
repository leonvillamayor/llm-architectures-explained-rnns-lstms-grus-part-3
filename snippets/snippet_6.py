# En PyTorch, esto se elige por capa:
rnn = nn.LSTM(input_size=128, hidden_size=256, num_layers=2)
# Por defecto usa kaiming_uniform_, pero para tanh es mejor Xavier
for name, param in rnn.named_parameters():
    if 'weight_ih' in name:
        nn.init.xavier_uniform_(param)   # W_ih: input → hidden
    elif 'weight_hh' in name:
        nn.init.orthogonal_(param)        # W_hh: hidden → hidden (clave en recurrentes)