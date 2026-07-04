# PyTorch: clip por norma global (recomendado)
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# Por valor: menos estable pero más simple
torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=0.5)