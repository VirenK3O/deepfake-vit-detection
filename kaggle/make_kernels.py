"""Writes one folder per Kaggle job under kaggle/kernels/.

Each folder has a kernel-metadata.json (which data to attach, GPU on) and a
small run.py that installs MTCNN, copies our code in, and runs one command.
Push a job with:  kaggle kernels push -p kaggle/kernels/<job>
"""

import json
import os

USER = "virenkadam"
CODE = f"{USER}/dfd-code"                     # private Kaggle dataset with the dfd/ package
DATA = ["xdxd003/ff-c23", "reubensuju/celeb-df-v2"]
EXTRACT_JOBS = ["dfd-extract-trainval", "dfd-extract-test", "dfd-extract-celeb-rest"]

JOBS = {
    # name: (command, attach raw videos?)
    "dfd-extract-trainval": ("python -m dfd.extract --sets ffpp_train ffpp_val --hash-check", True),
    "dfd-extract-test": ("python -m dfd.extract --sets ffpp_test ffpp_test_c40 celeb_test dfdc", True),
    "dfd-extract-celeb-rest": ("python -m dfd.extract --sets celeb_rest", True),
    "dfd-train-deit": ("python -m dfd.train --model deit_small --seeds 0 1 2 --save-model", False),
    "dfd-train-mobilevit": ("python -m dfd.train --model mobilevit_s --seeds 0 1 2 --save-model", False),
    "dfd-train-xception": ("python -m dfd.train --model xception --seeds 0 1 2 --save-model", False),
    "dfd-train-ablations": ("python -m dfd.train --model deit_small --probe --seeds 0 && "
                            "python -m dfd.train --model deit_small --scratch --seeds 0 && "
                            "python -m dfd.train --model mobilevit_s --scratch --seeds 0 && "
                            "python -m dfd.speed --out /kaggle/working/speed_kaggle_t4.csv", False),
}

RUN = '''import glob, os, shutil, subprocess

# Copy our code (the dfd-code dataset) to /tmp/code/dfd and run the job from there
code_dir = os.path.dirname(glob.glob("/kaggle/input/**/DFD_CODE", recursive=True)[0])
shutil.copytree(code_dir, "/tmp/code/dfd", dirs_exist_ok=True)
subprocess.run("pip install -q --no-deps facenet-pytorch", shell=True, check=True)
subprocess.run({command!r}, shell=True, check=True, cwd="/tmp/code")
'''

here = os.path.dirname(os.path.abspath(__file__))
for name, (command, raw_videos) in JOBS.items():
    folder = f"{here}/kernels/{name}"
    os.makedirs(folder, exist_ok=True)
    meta = {
        "id": f"{USER}/{name}", "title": name, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [CODE] + (DATA if raw_videos else []),
        "competition_sources": ["deepfake-detection-challenge"] if raw_videos else [],
        "kernel_sources": [] if raw_videos else [f"{USER}/{job}" for job in EXTRACT_JOBS],
    }
    json.dump(meta, open(f"{folder}/kernel-metadata.json", "w"), indent=2)
    open(f"{folder}/run.py", "w").write(RUN.format(command=command))
    print("wrote", folder)
