# Pseudocódigo del ciclo de entrenamiento
for epoch in range(epochs):
    for x_batch, y_batch in dataloader:
        y_pred = model(x_batch)              # forward
        loss = criterion(y_pred, y_batch)    # loss computation
        loss.backward()                       # backward (autograd)
        optimizer.step()                      # weight update
        optimizer.zero_grad()