import subprocess
import sys

def run_command(command):
    print(f"Executing: {command}")
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=True)
    stdout, stderr = process.communicate()
    if stdout:
        print(stdout.decode())
    if stderr:
        print(stderr.decode())
    return process.returncode

# Run the conversion script
print("Running conversion script...")
rc = run_command("python3 convert_dataset.py")
if rc != 0:
    print(f"Conversion failed with return code {rc}")
else:
    print("Conversion finished successfully.")
