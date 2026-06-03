import sys
import os
import re
import argparse
import shutil
import tempfile
import yaml
import subprocess
from threading import Timer

PROJECT_FOLDER = os.path.dirname(os.path.realpath(__file__))
YOLO_CONDA_ENV_NAME = os.environ.get("YOLOV5_ENV_NAME","ball_recognition")
YOLO_FOLDER = os.environ.get("YOLOV5_FOLDER","yolov5")
VERBOSE = os.environ.get("VERBOSE","False") == "True"

class Watchdog(object):
    def __init__(self, timeout, process):  # timeout in seconds
        self.timeout = timeout
        self.process = process
        self.timedout = False
        self.timer = Timer(self.timeout, self.processHandler)

    def __enter__(self):
        self.timer.start()
        return self

    def __exit__(self, *args):
        self.timer.cancel()

    def reset(self):
        self.timer.cancel()
        self.timer = Timer(self.timeout, self.processHandler)
        self.timer.start()

    def processHandler(self):
        print("Process timeout: %ds" % self.timeout)
        self.timedout = True
        while self.process.poll() == None:
            try:
                self.process.terminate()
            except:
                try:
                    self.process.kill()
                except:
                    pass

def save_log(log_file,output_lines):
    log_folder = os.path.dirname(log_file)
    os.makedirs(log_folder,exist_ok=True)
    lines = [(l + "\n").replace("\r","") for l in output_lines]
    with open(log_file,"wb") as fl:
        [fl.write(line.encode("utf-8","ignore")) for line in lines]
    return log_file

def execute(command,folder=None,watchdog_timer=None,parse_out=None):
    if folder is None:
        folder = os.getcwd()

    if not isinstance(command,str) and isinstance(command,list):
        command = " ".join([str(c) for c in command])

    printable_cmd = str(command)
    printable_cmd = "\n     -".join(re.split("\s+-",printable_cmd))
    #printable_cmd = "\n    --".join(re.split("\s+--",printable_cmd))


    print("   Folder   : " + folder)
    print("   Executing: " + printable_cmd)

    ansi_escape_7bit = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
    output_lines = []
    # Poll process for new output until finished
    process = subprocess.Popen(command,cwd=folder,shell=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)

    timed_out = False
    with Watchdog(watchdog_timer,process) as watchdog:
        while True:
            new_line = process.stdout.readline().decode("utf8").rstrip()
            if new_line.strip() == '' and process.poll() is not None:
                break
            watchdog.reset()
            new_line = ansi_escape_7bit.sub('', new_line)
            output_lines.append(new_line)
            if parse_out is not None:
                parse_out(new_line)
            if VERBOSE:
                sys.stdout.write("   > " + new_line + "\n")
            sys.stdout.flush()
        timed_out = watchdog.timedout

    output = process.communicate()[0].decode("utf8")
    exitCode = process.returncode

    debug_values = ( "\n" +
        "Command  : " + str(command).strip() + "\n" +
        "ExitCode : " + str(exitCode).strip() + "\n" +
        "Output   : " + str(output).strip() + "\n" +
        ("Timedout : " + str(watchdog_timer) + "s") if timed_out else "")

    return output_lines, debug_values


def parse_args():
    my_parser = argparse.ArgumentParser(description='Partial Training')
    my_parser.add_argument('-i', type=str, help="Input folder [png/jpg + txt]")
    my_parser.add_argument('-m', type=str, help="Reference Model [.pt]")
    my_parser.add_argument('-o', type=str, help="Output File path [pt|onnx|rt]")
    my_parser.add_argument('-t', type=str, help="Training output folder")
    my_parser.add_argument('-e', type=int, help="Epochs")
    my_parser.add_argument('-b', type=int, help="Batch size")
    my_parser.add_argument('-c', type=str, help="Classes name list [txt]")
    my_parser.add_argument('-x', action='store_true', help="Conversion only from reference model")
    my_parser.add_argument('-f', type=int, help="Freeze Layers")
    my_parser.add_argument('-d', type=str, help="Device [cpu,0,1,...]")
    args = my_parser.parse_args()
    if args.i is not None:
        args.i = os.path.abspath(args.i)
    if args.m is not None:
        args.m = os.path.abspath(args.m)
    if args.o is not None:
        args.o = os.path.abspath(args.o)
    if args.c is not None:
        args.c = os.path.abspath(args.c)
    if args.t is not None:
        args.t = os.path.abspath(args.t)
    return (args.i,args.m,args.o, args.e, args.b, args.c, args.t, args.x, args.f, args.d)

def pre_checks(user_folder,reference_model,output_file,n_epochs,batch_size,classes_names_file,training_out_folder,conversion_only):

    if (reference_model is None) or (not os.path.isfile(reference_model)):
        raise Exception("ERROR: Invalid reference model -m " + str(reference_model))

    if not conversion_only:
        if (user_folder is None) or (not os.path.isdir(user_folder)):
            raise Exception("ERROR: Invalid input folder -i " + str(user_folder))

        if (n_epochs is None) or (n_epochs <= 0):
            raise Exception("ERROR: Invalid number of epochs -e " + str(n_epochs))

        if (batch_size is None) or (batch_size <= 0):
            raise Exception("ERROR: Invalid number of batch_size -b " + str(batch_size))

        if (classes_names_file is None) or (not os.path.isfile(classes_names_file)):
            raise Exception("ERROR: Invalid classes name list -c " + str(classes_names_file))

        _names = extract_classess_name_list(classes_names_file)
        if len(_names) == 0:
            raise Exception("ERROR: Invalid classes name list, list empty " + str(classes_names_file))

    if (output_file is None) or output_file.rsplit(".")[1] not in ["pt","onnx","trt"]:
        raise Exception("ERROR: Invalid format for output file -o " + str(output_file))

    # yolo_folder = os.path.abspath(YOLO_FOLDER)
    # if (yolo_folder is None) or (not os.path.isdir(yolo_folder)):
    #     raise Exception("ERROR: Invalid YOLO folder " + str(yolo_folder))

    # if os.name == 'nt':
    #     convert_onnx_py = os.path.join(PROJECT_FOLDER, "convert_to_onnx.py")
    #     if not os.path.isfile(convert_onnx_py):
    #         raise Exception("ERROR: cannot find script: " + str(convert_onnx_py))

    # if os.name == 'nt':
    #     convert_trt_py = os.path.join(PROJECT_FOLDER, "onnx2tensorRT.py")
    #     if not os.path.isfile(convert_trt_py):
    #         raise Exception("ERROR: cannot find script: " + str(convert_trt_py))

    print("    Reference Model : " + str(reference_model))
    if not conversion_only:
        print("    Images folder   : " + str(user_folder))
        print("    Tr. Epochs      : " + str(n_epochs))
        print("    Tr. Batches     : " + str(batch_size))
        print("    Classes File    : " + str(classes_names_file))
        print("    - N. classes    : " + str(len(_names)))
    print("    Output          : " + str(output_file))
    if training_out_folder:
        print("    Output Folder   : " + str(training_out_folder))


def parse_input_folder(user_folder,tmp_folder):
    file_names = os.listdir(user_folder)
    file_names = [f.lower() for f in file_names]
    file_names_txt = [f.split(".txt")[0] for f in file_names if f.endswith(".txt")]

    txts = []
    imgs = []
    for f in file_names_txt:
        for img_format in ["png","jpg"]:
            if f"{f}.{img_format}".lower() in file_names:
                txts.append(f+".txt")
                imgs.append(f+"."+img_format)
                break

    txts = [os.path.join(user_folder, n) for n in txts]
    imgs = [os.path.join(user_folder, n) for n in imgs]

    non_empty_txts = []
    non_empty_imgs = []
    for t,m in zip(txts,imgs):
        lines = []
        with open(t) as fp:
            lines = fp.readlines()
        lines = [l for l in lines if l.strip() != ""]
        if len(lines) > 0:
            non_empty_txts.append(t)
            non_empty_imgs.append(m)

    txts = non_empty_txts
    imgs = non_empty_imgs

    input_folder = os.path.join(tmp_folder,"input_files")
    if len(txts + imgs) != 0:
        os.makedirs(input_folder,exist_ok=True)

    for f in txts + imgs:
        src = f
        dst = os.path.join(input_folder,os.path.basename(f))
        shutil.copyfile(src,dst)

    return input_folder

def extract_classess_name_list(classes_names_file):
    lines = []
    with open(classes_names_file) as fp:
        lines = fp.readlines()

    names = [l.strip() for l in lines if l.strip() != ""]

    error_repetitions = []
    for name in names:
        count = len([n for n in names if name == n])
        if count > 1:
            error_repetitions.append(name)
    if error_repetitions:
        raise Exception("Class name repeated: "+",".join(error_repetitions))

    return names
def generate_input_yaml(input_folder,classes_names,tmp_folder):

    yaml_config_name = os.path.join(tmp_folder, "dataset.yaml")

    data = {
        "train": input_folder,
        "val": input_folder,
        "nc": len(classes_names),
        "names": classes_names
    }

    with open(yaml_config_name, 'w', ) as f:
        yaml.dump(data, f, sort_keys=False)

    return yaml_config_name

def img_rotation(input_folder,angle,tmp_folder):
    rotate_py = os.path.join(PROJECT_FOLDER,"rotate.py")
    n_files = len([f for f in os.listdir(input_folder) if "rotated" not in f])
    command = [
        "python", rotate_py,
        "-i", input_folder,
        "-a", angle
    ]

    try:
        output_lines, debug_values = execute(command,PROJECT_FOLDER,20)  # pt_to_onnx
    except Exception as e:
        raise Exception("Failed execution of input rotation:\n" + str(e)) from None

    log_file = save_log(os.path.join(tmp_folder, "logs", "03_rotate"+str(angle)+".log"), output_lines)
    debug_values = debug_values + "\n" + "Log file : " + str(log_file)

    new_n_files = len([f for f in os.listdir(input_folder) if "rotated_"+str(angle) in f])
    if new_n_files != n_files:
        raise Exception(f"Rotated files missing, count: {new_n_files} expected: {n_files}. Details: {debug_values}") from None

    return None

def train_yolov5(yaml_file,reference_model,batch_size,n_epochs,tmp_folder,freeze_layers=None,device=None):

    #  parser.add_argument('--project', default=ROOT / 'runs/detect', help='save results to project/name')
    #  parser.add_argument('--name', default='exp', help='save results to project/name')
    #  parser.add_argument('--exist-ok', action='store_true', help='existing project/name ok, do not increment')
    # yolo_folder = os.path.abspath(YOLO_FOLDER)
    train_out_folder = os.path.join(tmp_folder,"train_yolov5_out")
    os.makedirs(train_out_folder,exist_ok=True)


    command = [
        "yolo", "train",
        f"project={train_out_folder}",
        f"imgsz={160}",
        f"batch={batch_size}",
        f"epochs={n_epochs}",
        f"data={yaml_file}",
        f"model={reference_model}"
    ]

    if freeze_layers:
        command.extend(
            [f"freeze={freeze_layers}"]
        )

    if freeze_layers:
        command.extend(
            [f"device={device}",]
        )
        

    if os.name == 'nt':
        command = "conda.exe run -n".split() + [YOLO_CONDA_ENV_NAME] + ["--no-capture-output"] + command
    elif os.name == 'posix':
        command[0] = "python3"

    def epoch_parser(line):
        if not VERBOSE:
            lines = line.split("\r")
            c_epoch = None
            tot_epoch = None
            for line in lines:
                m = re.match(r"\s*(\d+)/(\d+)\s+",line)
                if m != None:
                    c_epoch = int(m.group(1))
                    tot_epoch = int(m.group(2))
            if c_epoch is not None and tot_epoch is not None:
                print("\r   Epoch %d/%d" % (c_epoch,tot_epoch), end='')


    try:
        output_lines, debug_values = execute(command,PROJECT_FOLDER,200,epoch_parser)  # train
    except Exception as e:
        raise Exception(f"Failed execution of Yolo v5 training:\n{e}") from None

    # Empty line from Epoch parsing
    print("")

    log_file = save_log(os.path.join(tmp_folder,"logs","04_train.log"),output_lines)
    debug_values = debug_values + "\n" + "Log file : " + str(log_file)

    train_path = os.path.join(train_out_folder,"train","weights")
    best_pt_path = os.path.join(train_path,"best.pt")
    if not os.path.isfile(best_pt_path):
        raise Exception(f"Checkpoint not generated. Cannot find {best_pt_path}. Details: {debug_values}") from None

    return train_out_folder, best_pt_path

def _del_file(path):
    if os.path.isfile(path):
        try:
            os.remove(path)
        except:
            pass
def pt_to_onnx(input_pt,tmp_folder,size=160):
    yolo_path = os.path.abspath(YOLO_FOLDER)



    if os.name == 'nt':
        convert_onnx_py = os.path.join(PROJECT_FOLDER,"convert_to_onnx.py")
        yolo_convert_onnx_py = os.path.join(yolo_path,os.path.basename(convert_onnx_py))

        _del_file(yolo_convert_onnx_py)
        shutil.copyfile(convert_onnx_py,yolo_convert_onnx_py)

        out_onnx = input_pt.rsplit(".",1)[0] + ".onnx"

        command = [
            "python",yolo_convert_onnx_py,
            "-i", input_pt,
            "-o", out_onnx,
            "-s", "1x%dx%dx%d" % (3,size,size)
        ]
        command = "conda.exe run -n".split() + [YOLO_CONDA_ENV_NAME] + ["--no-capture-output"] + command
    elif os.name == 'posix':
        command = [
            "python3", "models/export.py",
            "--weights", input_pt,
            "--img-size", size,
            "--batch-size", 1,
        ]
        command[0] = "python3"

    try:
        output_lines, debug_values = execute(command,yolo_path,250)  # pt_to_onnx

    except Exception as e:
        if not os.path.isfile(out_onnx):
            raise Exception("Could not execute Conversion .py->.onnx: "+str(e)) from None

    log_file = save_log(os.path.join(tmp_folder, "logs", "05_pt2onnx.log"), output_lines)
    debug_values = debug_values + "\n" + "Log file : " + str(log_file)

    if not os.path.isfile(out_onnx):
        raise Exception("Missing output file: "+str(out_onnx) + ". Details: "+str(debug_values)) from None

    if os.name == 'nt':
        _del_file(yolo_convert_onnx_py)

    return out_onnx

def onnx_to_trt(input_onnx,tmp_folder):

    convert_trt_py = os.path.join(PROJECT_FOLDER,"onnx2tensorRT.py")

    out_trt = input_onnx.rsplit(".",1)[0] + ".trt"

    if os.name == 'posix':
        command = [
            "onnx2trt",
            input_onnx,
            "-o", out_trt
        ]
    elif os.name == 'nt':
        command = [
            "python",convert_trt_py,
            "-i", input_onnx,
            "-o", out_trt
        ]
        command = "conda.exe run -n".split() + [os.environ['CONDA_DEFAULT_ENV']] + ["--no-capture-output"] + command

    try:
        output_lines, debug_values = execute(command,watchdog_timer=200)  # onnx_to_trt
    except Exception as e:
        raise Exception("Could not execute Conversion .py->.onnx: "+str(e)) from None

    log_file = save_log(os.path.join(tmp_folder, "logs", "06_onnx2trt.log"), output_lines)
    debug_values = debug_values + "\n" + "Log file : " + str(log_file)

    if not os.path.isfile(out_trt):
        raise Exception("Missing output file: " + str(out_trt) + ". Details: " + str(debug_values)) from None

    return out_trt

def copy_file(src,dst):
    if src == dst:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.isfile(dst):
        try:
            os.remove(dst)
        except:
            pass
    shutil.copyfile(src,dst)

def main():
    tmp_folder = tempfile.mkdtemp(prefix="htrain_")
    print("Using temporary folder: "+ tmp_folder)

    user_folder,\
    reference_model, \
    output_file, \
    n_epochs, \
    batch_size, \
    classes_names_file, \
    training_out_folder, \
    conversion_only, \
    freeze_layers, \
    device = parse_args()

    print("\n1) 🕵️‍Check...")
    pre_checks(user_folder,reference_model,output_file,n_epochs,batch_size,classes_names_file,training_out_folder,conversion_only)
    requested_format = output_file.lower().rsplit(".",1)[1]

    if conversion_only:
        original_format = reference_model.lower().rsplit(".", 1)[1]
        if original_format == "pt":
            _tmp_train_out_pt = reference_model
        elif original_format == "onnx":
            _tmp_onnx_path = reference_model
    else:
        ########################
        # 1 Training Preparation
        ########################
        print("\n2) 📅 Preparation...")
        classes_names = extract_classess_name_list(classes_names_file)
        input_folder = parse_input_folder(user_folder,tmp_folder)
        yaml_file = generate_input_yaml(input_folder,classes_names,tmp_folder)
        print("   Dataset: " + str(yaml_file))

        ########################
        # 2 Augmentation...
        #######################
        # print("\n3) 💹 Augmentation...")
        # for angle in [90,180,270]:
        #     print("   📐 Rotation " + str(angle) + " degree...")
        #     img_rotation(input_folder, angle, tmp_folder)

        ########################
        # 3 Training
        ########################
        print("\n4) 💪 Training...")
        train_out_dir, _tmp_train_out_pt = train_yolov5(
            yaml_file,
            reference_model,
            batch_size,
            n_epochs,
            tmp_folder,
            freeze_layers,
            device
        )
        if training_out_folder:
            os.makedirs(training_out_folder,exist_ok=True)
            shutil.copytree(train_out_dir,training_out_folder,dirs_exist_ok=True)

        pytorch_file = output_file.rsplit(".",1)[0] + ".pt"
        copy_file(_tmp_train_out_pt,pytorch_file)
        print("   Train dir: " + str(training_out_folder))
        print("   Output PT: " + str(pytorch_file))

    ########################
    # 4 Conversion
    #######################
    if requested_format in ["onnx","trt"] and ((not conversion_only) or original_format in ["pt"]):
        print("\n5) 🔧 Convert .pt -> .onnx")
        _tmp_onnx_path = pt_to_onnx(_tmp_train_out_pt,tmp_folder)
        onnx_file = output_file.rsplit(".", 1)[0] + ".onnx"
        copy_file(_tmp_onnx_path, onnx_file)
        print("   Output ONNX: " + str(onnx_file))

    if requested_format in ["trt"] and ((not conversion_only) or original_format in ["onnx","pt"]):
        print("\n6) 🔧 Convert .onnx -> .trt")
        _tmp_trt_path = onnx_to_trt(_tmp_onnx_path,tmp_folder)
        trt_file = output_file.rsplit(".", 1)[0] + ".trt"
        copy_file(_tmp_trt_path, trt_file)
        print("   Output TRT: " + str(trt_file))

    if training_out_folder:
        _tmp_log_folder = os.path.join(tmp_folder,"logs")
        log_folder = os.path.join(training_out_folder,"logs")
        shutil.copytree(_tmp_log_folder,log_folder,dirs_exist_ok=True)
        shutil.rmtree(tmp_folder,ignore_errors=True)
        print()
        print("The output folder with logs and training info:")
        print(" - "+str(training_out_folder))

    print("Done!")

if __name__ == "__main__":
    main()
