import glob, os, shutil, subprocess

# Copy our code (the dfd-code dataset) to /tmp/code/dfd and run the job from there
code_dir = os.path.dirname(glob.glob("/kaggle/input/**/DFD_CODE", recursive=True)[0])
shutil.copytree(code_dir, "/tmp/code/dfd", dirs_exist_ok=True)
subprocess.run("pip install -q --no-deps facenet-pytorch", shell=True, check=True)
subprocess.run('python -m dfd.extract --sets ffpp_test ffpp_test_c40 celeb_test dfdc', shell=True, check=True, cwd="/tmp/code")
