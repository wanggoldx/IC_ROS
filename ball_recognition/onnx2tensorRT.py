import tensorrt as trt
import argparse


def parse_args():
    my_parser = argparse.ArgumentParser(description='Convert .onnx to TensorRT .trt')
    my_parser.add_argument('-i', type=str, help="Input file .onnx")
    my_parser.add_argument('-o', type=str, help="Output file .trt")
    args = my_parser.parse_args()
    return args.i, args.o

def main():
    input_onnx, output_trt = parse_args()
    engine = build_engine(input_onnx)

    with open(output_trt, 'wb') as f:
        f.write(bytearray(engine))

    print("Input  : " + input_onnx)
    print("Output : " + output_trt)


def build_engine(model_file): #, max_ws=512 * 1024 * 1024, fp16=False):
    print("building engine")
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(TRT_LOGGER)
    # builder.fp16_mode = fp16
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.TF32)
    #config.max_workspace_size = max_ws
    # if fp16:
    config.flags |= 1 << int(trt.BuilderFlag.FP16)

    explicit_batch = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(explicit_batch)
    with trt.OnnxParser(network, TRT_LOGGER) as parser:
        with open(model_file, 'rb') as model:
            parsed_ok = parser.parse(model.read())
            print("network.num_layers", network.num_layers)
            # last_layer = network.get_layer(network.num_layers - 1)
            # network.mark_output(last_layer.get_output(0))
            engine = builder.build_serialized_network(network, config)
            return engine


if __name__ == "__main__":
    main()