def update_cell_state(C_prev, f_t, i_t, C_tilde):
    return f_t * C_prev + i_t * C_tilde  # element-wise