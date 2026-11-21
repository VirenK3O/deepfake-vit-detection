import glob, os, shutil, subprocess

# Copy our code (the dfd-code dataset) to /tmp/code/dfd and run the job from there
code_dir = os.path.dirname(glob.glob("/kaggle/input/**/DFD_CODE", recursive=True)[0])
shutil.copytree(code_dir, "/tmp/code/dfd", dirs_exist_ok=True)
subprocess.run("pip install -q --no-deps facenet-pytorch", shell=True, check=True)
subprocess.run('python -m dfd.train --model mobilevit_s --seeds 0 1 2 --save-model', shell=True, check=True, cwd="/tmp/code")
