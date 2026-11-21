import glob, os, shutil, subprocess

# Copy our code (the dfd-code dataset) to /tmp/code/dfd and run the job from there
code_dir = os.path.dirname(glob.glob("/kaggle/input/**/DFD_CODE", recursive=True)[0])
shutil.copytree(code_dir, "/tmp/code/dfd", dirs_exist_ok=True)
subprocess.run("pip install -q --no-deps facenet-pytorch", shell=True, check=True)
subprocess.run('python -m dfd.train --model deit_small --probe --seeds 0 && python -m dfd.train --model deit_small --scratch --seeds 0 && python -m dfd.train --model mobilevit_s --scratch --seeds 0 && python -m dfd.speed --out /kaggle/working/speed_kaggle_t4.csv', shell=True, check=True, cwd="/tmp/code")
