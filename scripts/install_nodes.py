import subprocess
def upload_project(addr):
    subprocess.run(["scp", 
                    "-r", "/data/code/PythonProjects/DiffPitcher/dynamic-pitchshift/release_build_out", 
                    "pitchfix@"+addr+":/home/pitchfix/"])
def update_project(addr):
    print(addr)
    subprocess.run(["rsync", 
                    "-avz", 
                    "/data/code/PythonProjects/DiffPitcher/dynamic-pitchshift/release_build_out/",
                    "pitchfix@"+addr+":/home/pitchfix/release_build_out"])
def check_dir(addr):
    subprocess.run(["ssh", "pitchfix@"+addr, "ls /home/pitchfix/release_build_out"])

def remove_nested_release_build_out(addr):
    """删除因 rsync 源路径缺少尾斜杠而错误创建的嵌套目录"""
    subprocess.run(["ssh", "pitchfix@"+addr,
                    "rm -rf /home/pitchfix/release_build_out/release_build_out"])

def create_user(addr):
    subprocess.run(["ssh", "root@"+addr, "export DEBIAN_FRONTEND=noninteractive ; apt-get update -y ; apt-get install -y -o Dpkg::Options::='--force-confdef' -o Dpkg::Options::='--force-confold' openssh-server rsync screen; "+\
                    "adduser pitchfix --disabled-password ; mkdir /home/pitchfix/.ssh ; "+\
                    "echo 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIIhOe2adxcu23NsZ3xZx9wsquSG3y2W8IOlGjES3fESb xiaoyu@localhost' > /home/pitchfix/.ssh/authorized_keys && "+\
                    "chown -R pitchfix /home/pitchfix/.ssh/ && chgrp -R pitchfix /home/pitchfix/.ssh/ ; "])

def install_conda(addr):
    subprocess.run(["ssh", "pitchfix@"+addr, "if [ ! -f /home/pitchfix/miniconda3/bin/conda ]; then "+\
                    "bash /home/pitchfix/release_build_out/Miniconda3-latest-Linux-x86_64.sh -b -p /home/pitchfix/miniconda3 && "+\
                    "/home/pitchfix/miniconda3/bin/conda init bash ; "+\
                    "fi"])

def create_env(addr):
    subprocess.run(["ssh", "pitchfix@"+addr, "source /home/pitchfix/miniconda3/etc/profile.d/conda.sh && "+\
                    "conda create -n pitchfix python=3.10 "+\
                    "-c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge "+\
                    "--override-channels -y"])

def install_requirements_in_screen(addr):
    subprocess.run(["ssh", "pitchfix@"+addr, "screen -dmS pitchfix_pip_install bash -c "+\
                    "'source /home/pitchfix/miniconda3/etc/profile.d/conda.sh && "+\
                    "conda activate pitchfix && "+\
                    "pip install -r /home/pitchfix/release_build_out/requirements.txt -i https://mirrors.aliyun.com/pypi/simple/ | tee /home/pitchfix/pip_install.log'"])

def check_pitchfix_env(addr):
    subprocess.run(["ssh", "pitchfix@"+addr, "source /home/pitchfix/miniconda3/etc/profile.d/conda.sh && "+\
                    "if ! command -v conda &> /dev/null; then echo '[ERROR] conda not found'; exit 1; fi && "+\
                    "if ! conda env list | grep -q '^pitchfix '; then echo '[ERROR] pitchfix env not found'; exit 1; fi && "+\
                    "conda activate pitchfix && "+\
                    "echo '[OK] pitchfix env exists, python:' $(python --version 2>&1) && "+\
                    "echo '[OK] installed packages:' && pip list | grep -iE 'torch|fastapi|uvicorn|numpy|librosa'"])

def check_gpu_count(addr):
    result = subprocess.run(
        ["ssh", "pitchfix@"+addr,
         "nvidia-smi"],
        capture_output=True,
        text=True
    )
    count = result.stdout.strip()
    print(f"{addr}: {count} GPU(s)")


# check_pitchfix_env("192.168.111.10")
# check_pitchfix_env("192.168.111.12")
# check_pitchfix_env("192.168.111.15")
# check_pitchfix_env("192.168.111.30")
# check_pitchfix_env("192.168.111.32")
# check_pitchfix_env("192.168.111.52")
# check_pitchfix_env("192.168.111.33")

# install_requirements_in_screen("192.168.111.10")
# install_requirements_in_screen("192.168.111.12")
# install_requirements_in_screen("192.168.111.15")
# install_requirements_in_screen("192.168.111.30")
# install_requirements_in_screen("192.168.111.32")
# install_requirements_in_screen("192.168.111.52")
# install_requirements_in_screen("192.168.111.33")

# check_gpu_count("192.168.111.10")
# check_gpu_count("192.168.111.12")
# check_gpu_count("192.168.111.15")
# check_gpu_count("192.168.111.30")
# check_gpu_count("192.168.111.32")
# check_gpu_count("192.168.111.52")
# check_gpu_count("192.168.111.33")

update_project("192.168.111.4")
update_project("192.168.111.6")
update_project("192.168.111.8")
update_project("192.168.111.14")
update_project("192.168.111.10")
update_project("192.168.111.12")
update_project("192.168.111.15")
update_project("192.168.111.30")
update_project("192.168.111.32")
update_project("192.168.111.52")
update_project("192.168.111.33")

# 如需清理错误创建的嵌套目录，取消下面注释并执行
# remove_nested_release_build_out("192.168.111.4")
# remove_nested_release_build_out("192.168.111.6")
# remove_nested_release_build_out("192.168.111.8")
# remove_nested_release_build_out("192.168.111.14")
# remove_nested_release_build_out("192.168.111.10")
# remove_nested_release_build_out("192.168.111.12")
# remove_nested_release_build_out("192.168.111.15")
# remove_nested_release_build_out("192.168.111.30")
# remove_nested_release_build_out("192.168.111.32")
# remove_nested_release_build_out("192.168.111.52")
# remove_nested_release_build_out("192.168.111.33")
