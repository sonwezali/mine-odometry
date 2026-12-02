# Development Environment Setup Guide

This project uses a **VS Code Dev Container** so all 3 team members run the exact same **ROS 2 Jazzy + Gazebo Harmonic + Clearpath Husky + Nav2 + PyTorch + evo** environment without installing ROS manually.

Follow the section for your operating system below:
- [Important: Container Change Policy](#important-container-change-policy)
- [Windows Setup (WSL2 + Docker Desktop + VS Code)](#windows-setup-step-by-step)
- [Linux + NVIDIA Setup](#linux--nvidia-setup)
- [Verify Your Setup Inside the Container](#verify-your-setup-inside-the-container)
- [Git Branching Workflow](#git-branching-workflow)
- [Daily Workflow & Troubleshooting](#daily-workflow--troubleshooting)

---

## Important: Container Change Policy

> **Do NOT modify anything inside `.devcontainer/` (`Dockerfile` or `devcontainer.json`) without informing the team first.**

- Any change to the container image affects everyone's build, dependencies, and simulation results.
- If you need a new package (apt or Python), a different ROS 2 dependency, or a container setting change, **message the team and check with the container maintainer before editing `.devcontainer/`**.
- If you are using an AI assistant / LLM to troubleshoot an error, **do not let it edit `.devcontainer/Dockerfile` or `devcontainer.json`**—ask the team first so we can keep everyone on the exact same environment.
- Once an approved change is pushed to `.devcontainer/`, everyone will be notified to run **`Dev Containers: Rebuild and Reopen in Container`**.

---

## Windows Setup (Step-by-Step)

> **Important Rule:** Always keep the project folder **inside WSL2 (Ubuntu)** (for example, `~/mine-odometry`), **not** in `C:\Users\...`. Putting ROS/Docker projects on `C:\` makes builds and Gazebo simulations very slow and causes file-permission bugs.

### Step 1: Install WSL2 (Ubuntu)
1. Open **PowerShell as Administrator** (Start menu → type `PowerShell` → right-click → **Run as administrator**).
2. Run:
   ```powershell
   wsl --install -d Ubuntu-24.04
   ```
3. **Restart your computer** if Windows asks you to.
4. After restarting, open the **Ubuntu 24.04** app from the Start menu. It will ask you to create a Linux username and password (this is separate from your Windows password; typing the password shows nothing on screen, which is normal).

### Step 2: Install Docker Desktop
1. Download and install **Docker Desktop for Windows** from <https://www.docker.com/products/docker-desktop/>.
2. Open Docker Desktop and go to **Settings** (gear icon):
   - **General**: Make sure **Use the WSL 2 based engine** is checked.
   - **Resources → WSL Integration**: Turn on **Enable integration with my default WSL distro**, and toggle **Ubuntu-24.04** **ON**.
3. Click **Apply & Restart**. Keep Docker Desktop running whenever you work on the project.

### Step 3: Install VS Code and Required Extensions
1. Install **Visual Studio Code** on Windows from <https://code.visualstudio.com/>.
2. Open VS Code, click the **Extensions** icon on the left (`Ctrl+Shift+X`), and install these two Microsoft extensions:
   - **WSL** (`ms-vscode-remote.remote-wsl`)
   - **Dev Containers** (`ms-vscode-remote.remote-containers`)

### Step 4: Clone the Repository *Inside* WSL2
1. Open the **Ubuntu 24.04** terminal from the Start menu.
2. Make sure you are in your Linux home directory (`~`) and clone the repo there:
   ```bash
   cd ~
   git clone git@github.com:sonwezali/mine-odometry.git
   cd mine-odometry
   ```
   *(If you haven't set up SSH keys with GitHub in WSL2 yet, you can use HTTPS instead: `git clone https://github.com/sonwezali/mine-odometry.git`.)*
   *(Double-check by running `pwd`. It should print `/home/<your-username>/mine-odometry`—**not** `/mnt/c/...`.)*

### Step 5: Open in VS Code Dev Container
1. From that same Ubuntu terminal inside `~/mine-odometry`, run:
   ```bash
   code .
   ```
   VS Code will open connected to WSL2 (you will see `WSL: Ubuntu-24.04` in the bottom-left corner).
2. Press `Ctrl+Shift+P` to open the Command Palette, type:
   ```text
   Dev Containers: Reopen in Container
   ```
   and press Enter.
3. When VS Code asks which configuration to use, select:
   **`Mine Odometry (Windows WSL2)`**
4. Wait **5–15 minutes** the first time while Docker downloads and builds the container image (it includes ROS 2 Jazzy, Gazebo Harmonic, Clearpath Husky, Nav2, and PyTorch). After the first build, reopening takes only a few seconds.

*(Optional — if your Windows PC has an NVIDIA GPU and you want CUDA GPU acceleration inside the container, you can add `"--gpus=all"` to `runArgs` in `.devcontainer/wsl2/devcontainer.json` locally—just don't commit that change if other teammates don't have NVIDIA GPUs.)*

---

## Linux + NVIDIA Setup

### Prerequisites
1. **Docker Engine** installed and your user added to the `docker` group (`sudo usermod -aG docker $USER`, then log out and back in).
2. **NVIDIA Container Toolkit** installed and configured for Docker:
   - Follow <https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html>
   - Verify with: `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi`
3. **VS Code** with the **Dev Containers** extension (`ms-vscode-remote.remote-containers`).

### Open the Project
1. Open the repo folder in VS Code.
2. Press `Ctrl+Shift+P` → **`Dev Containers: Reopen in Container`**.
3. Select **`Mine Odometry (Linux + NVIDIA)`**.

---

## Verify Your Setup Inside the Container

Once VS Code finishes reopening (bottom-left says `Dev Container: Mine Odometry ...`), open a terminal inside VS Code (`Ctrl+` `` ` ``) and run:

```bash
# 1. Check ROS 2 Jazzy & Gazebo Harmonic
echo "ROS_DISTRO: $ROS_DISTRO"
gz sim --version

# 2. Check PyTorch (prints True if NVIDIA GPU is active, False if running on CPU—both work!)
python3 -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"

# 3. Check evo
evo_ape --help | head -n 5

# 4. Check Clearpath Husky simulator package
ros2 pkg list | grep clearpath
```

To test that Gazebo's GUI opens cleanly on your screen:
```bash
gz sim -v 4 empty.sdf
```
You should see the Gazebo Harmonic window appear. Close it with `Ctrl+C` in the terminal.

---

## Git Branching Workflow

> **Rule:** Never commit or push directly to `main`. Always work on your own branch and merge via a **Pull Request** on GitHub.

1. **Before starting new work**, update `main` and create a branch named after your track or feature (for example, `sim/husky-world`, `ekf/online-calib`, or `ml/hessian-net`):
   ```bash
   git checkout main
   git pull origin main
   git checkout -b <your-name>/<short-feature-name>
   ```
2. **Save and push your changes** regularly:
   ```bash
   git status
   git add <files-you-changed>
   git commit -m "short description of what you changed"
   git push -u origin <your-name>/<short-feature-name>
   ```
3. **Merge into `main`**: Open a **Pull Request** on GitHub and let the team review before merging.
4. **Stay up to date** with other teammates' merged work:
   ```bash
   git fetch origin
   git merge origin/main
   ```

---

## Daily Workflow & Troubleshooting

- **Building ROS 2 packages**: Inside the container terminal at `/workspace`, run:
  ```bash
  colcon build --symlink-install
  source install/setup.bash
  ```
- **When someone updates `.devcontainer/Dockerfile`**: Press `Ctrl+Shift+P` → **`Dev Containers: Rebuild and Reopen in Container`**.
- **Gazebo window doesn't open on Linux**: Run `xhost +local:docker` in a host terminal (outside VS Code) and try again.
- **Gazebo is slow or black screen on Windows**: Make sure Windows and WSL2 are up to date (`wsl --update` in Windows PowerShell, then restart WSL with `wsl --shutdown`).
- **Git complains about line endings**: `.gitattributes` enforces Linux (`LF`) line endings automatically. Always run `git` commands inside the Dev Container or WSL2 terminal.
