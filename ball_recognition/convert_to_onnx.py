import os
import torch
import argparse

PROJECT_FOLDER = os.path.dirname(os.path.realpath(__file__))

def parse_args():
    my_parser = argparse.ArgumentParser(description='Conversion PyTorch checkpoint to ONNX format')
    my_parser.add_argument('-i', type=str, help="Input checkpoint [.pt]")
    my_parser.add_argument('-o', type=str, help="Output checkpoint [.onnx]")
    my_parser.add_argument('-s', type=str, help="Input Size in format <layers>x<height>x<width>")
    args = my_parser.parse_args()

    args.i = os.path.abspath(args.i)
    args.o = os.path.abspath(args.o)

    if "x" not in args.s and len(args.s.split("x")) != 3:
        raise Exception("Size must be in the format <layers>x<height>x<width>")
    size = [1] + [int(x) for x in args.s.split("x")]
    return args.i, args.o, size

def conversion(input_file_pt, output_file_onnx, size):
    device = torch.device('cpu')
    model = torch.load(input_file_pt, map_location=device,weights_only=False)['model'].float()
    input_size = torch.zeros(size)

    torch.onnx.export(model, input_size, output_file_onnx, opset_version=18,verbose=True)

def main():
    input_file_pt, output_file_onnx, size = parse_args()
    print("- input: " + input_file_pt)
    print("- output: " + output_file_onnx)
    print("- network input size: " + str(size))
    conversion(input_file_pt, output_file_onnx, size)
    print("Done!")


if __name__ == "__main__":
    main()