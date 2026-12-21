def count_decoder_rows(module, inputs):
    module.measured_forward_rows += int(inputs[0].shape[0])
