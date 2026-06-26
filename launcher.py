# -*- coding: utf-8 -*-
"""
Smart launcher for wind power prediction system.
Handles Python detection, dependency installation, and Streamlit config.
All Chinese text lives here to avoid encoding issues in batch files.
"""
import os
import sys
import subprocess
import time
import shutil
import tempfile
import glob as glob_module


def print_step(msg, step_num=None):
    """Print a visible progress step."""
    if step_num:
        prefix = f"[{step_num}/6]"
    else:
        prefix = "     "
    print(f"\n{prefix} {msg}")
    print("-" * 50)


def detect_python():
    """
    Thoroughly scan for Python installations.
    Check: PATH, common install locations, Windows registry.
    """
    print_step("正在检测 Python 环境，请稍候...", 1)

    candidates = []

    # 1) Check 'python' and 'python3' on PATH
    for cmd in ['python', 'python3', 'py']:
        path = shutil.which(cmd)
        if path:
            candidates.append(('PATH', cmd, path))

    # 2) Check common Python install directories
    common_dirs = [
        os.path.expandvars(r'%LOCALAPPDATA%\Programs\Python'),
        os.path.expandvars(r'%PROGRAMFILES%\Python*'),
        os.path.expandvars(r'%PROGRAMFILES(X86)%\Python*'),
        r'C:\Python*',
        os.path.expandvars(r'%LOCALAPPDATA%\Microsoft\WindowsApps'),
        os.path.expandvars(r'%APPDATA%\Python'),
    ]

    for base_dir in common_dirs:
        # Expand globs
        if '*' in base_dir:
            matches = glob_module.glob(base_dir)
        else:
            matches = [base_dir] if os.path.isdir(base_dir) else []

        for match in matches:
            for exe_name in ['python.exe', 'python3.exe']:
                exe_path = os.path.join(match, exe_name)
                if os.path.isfile(exe_path) and exe_path not in [c[2] for c in candidates]:
                    candidates.append(('common', exe_name, exe_path))

    # 3) Check Windows Store Python via 'where'
    try:
        result = subprocess.run(
            ['where', 'python'], capture_output=True, text=True, timeout=5,
            shell=True
        )
        for line in result.stdout.strip().split('\n'):
            line = line.strip()
            if line and os.path.isfile(line) and line not in [c[2] for c in candidates]:
                candidates.append(('where', 'python', line))
    except Exception:
        pass

    if not candidates:
        print("\n" + "=" * 60)
        print("  ❌ 未找到 Python！")
        print("=" * 60)
        print("\n  请手动安装 Python 3.9 或更高版本：")
        print("  1. 打开浏览器访问: https://www.python.org/downloads/")
        print("  2. 下载并安装 Python（务必勾选 'Add Python to PATH'）")
        print("  3. 重新运行本程序\n")
        input("按回车键退出...")
        sys.exit(1)

    # Try each candidate to find a working Python >= 3.9
    for source, cmd, path in candidates:
        try:
            result = subprocess.run(
                [path, '--version'], capture_output=True, text=True, timeout=10
            )
            version_str = result.stdout.strip() + result.stderr.strip()
            print(f"    发现: {path}")
            print(f"    版本: {version_str}")

            # Parse version
            if 'Python' in version_str:
                v = version_str.replace('Python ', '').strip()
                parts = v.split('.')
                if len(parts) >= 2:
                    major, minor = int(parts[0]), int(parts[1])
                    if major == 3 and minor >= 9:
                        print(f"    ✅ 选择此版本\n")
                        return path
                    else:
                        print(f"    ⚠️ 版本过低（需要 >= 3.9），跳过")
        except Exception as e:
            print(f"    ⚠️ 无法运行: {e}")
            continue

    # Fallback: return first available python
    if candidates:
        fallback = candidates[0][2]
        print(f"\n    ⚠️ 使用可用版本: {fallback}")
        return fallback

    print("\n未找到可用的 Python 3.9+ 版本！")
    input("按回车键退出...")
    sys.exit(1)


def setup_streamlit_config():
    """
    Disable Streamlit email prompt and telemetry.
    Writes config files to user's .streamlit directory.
    """
    print_step("正在配置 Streamlit 运行环境...", 2)

    streamlit_dir = os.path.join(os.path.expanduser('~'), '.streamlit')

    try:
        os.makedirs(streamlit_dir, exist_ok=True)
    except Exception:
        pass

    # Credentials file — suppress email prompt
    cred_path = os.path.join(streamlit_dir, 'credentials.toml')
    try:
        with open(cred_path, 'w', encoding='utf-8') as f:
            f.write('[general]\nemail = ""\n')
        print(f"    ✅ 已配置: {cred_path}")
    except Exception as e:
        print(f"    ⚠️ 无法写入凭据文件: {e}")

    # Config file — disable telemetry and warnings
    cfg_path = os.path.join(streamlit_dir, 'config.toml')
    try:
        with open(cfg_path, 'w', encoding='utf-8') as f:
            f.write('[browser]\ngatherUsageStats = false\n')
            f.write('[server]\nenableXsrfProtection = false\nenableCORS = false\nheadless = true\n')
            f.write('[client]\nshowErrorDetails = false\ntoolbarMode = "minimal"\n')
        print(f"    ✅ 已配置: {cfg_path}")
    except Exception as e:
        print(f"    ⚠️ 无法写入配置文件: {e}")

    # Set environment variable as belt-and-suspenders
    os.environ['STREAMLIT_SERVER_HEADLESS'] = 'true'
    os.environ['STREAMLIT_BROWSER_GATHER_USAGE_STATS'] = 'false'


def install_dependencies(python_path):
    """Install required packages with visible progress."""
    print_step("正在安装项目依赖包，请耐心等待...", 3)

    # Upgrade pip first
    print("    (1/2) 升级 pip...")
    try:
        subprocess.run(
            [python_path, '-m', 'pip', 'install', '--upgrade', 'pip', '-q'],
            timeout=120, check=False
        )
    except Exception:
        pass

    # Core dependencies
    deps = [
        'streamlit>=1.28.0',
        'numpy>=1.24.0',
        'pandas>=2.0.0',
        'matplotlib>=3.7.0',
        'scikit-learn>=1.3.0',
        'tensorflow>=2.13.0',
        'openpyxl>=3.1.0',
    ]

    print(f"    (2/2) 安装 {len(deps)} 个依赖包...")
    print(f"    这可能需要 3-10 分钟，取决于网络速度...\n")

    for i, dep in enumerate(deps, 1):
        pkg_name = dep.split('>=')[0]
        print(f"    [{i}/{len(deps)}] 正在安装 {pkg_name}...", end=' ', flush=True)

        try:
            result = subprocess.run(
                [python_path, '-m', 'pip', 'install', dep, '-q', '--disable-pip-version-check'],
                capture_output=True, text=True, timeout=600
            )
            if result.returncode == 0:
                print("✅ 完成")
            else:
                print(f"⚠️ 警告（将继续运行）")
        except subprocess.TimeoutExpired:
            print("⏱️ 超时（将继续运行）")
        except Exception as e:
            print(f"⚠️ 异常: {e}")

    print(f"\n    ✅ 依赖安装流程结束")


def launch_streamlit(python_path, app_path):
    """Launch Streamlit and open browser."""
    print_step("正在启动风电功率预测系统...", 4)
    print("    浏览器将自动打开，请稍候...\n")

    # Set env vars before launch
    env = os.environ.copy()
    env['STREAMLIT_SERVER_HEADLESS'] = 'true'
    env['STREAMLIT_BROWSER_GATHER_USAGE_STATS'] = 'false'
    env['STREAMLIT_SERVER_RUN_ON_SAVE'] = 'false'
    env['STREAMLIT_SERVER_PORT'] = '8501'

    # Launch streamlit
    cmd = [
        python_path, '-m', 'streamlit', 'run', app_path,
        '--server.port=8501',
        '--server.headless=true',
        '--browser.gatherUsageStats=false',
        '--server.enableXsrfProtection=false',
        '--server.enableCORS=false',
        '--browser.serverAddress=localhost',
    ]

    print("    " + "=" * 50)
    print("    🌬️  风电功率预测系统正在运行")
    print("    📍 地址: http://localhost:8501")
    print("    🛑 按 Ctrl+C 可停止程序")
    print("    " + "=" * 50 + "\n")

    try:
        subprocess.run(cmd, env=env, check=False)
    except KeyboardInterrupt:
        print("\n\n系统已停止。")
    except Exception as e:
        print(f"\n运行出错: {e}")
        input("\n按回车键退出...")


def main():
    """Main entry point."""
    os.system('title 风电功率预测系统 - 启动中...' if os.name == 'nt' else '')

    print("\n" + "=" * 60)
    print("   🌬️  风电场发电功率短期预测系统")
    print("   基于 CNN-LSTM 深度学习模型")
    print("=" * 60)
    print("\n   本程序将自动完成以下步骤：")
    print("   ① 检测 Python 环境")
    print("   ② 配置运行参数")
    print("   ③ 安装依赖包")
    print("   ④ 启动预测系统\n")

    # Step 1: Find Python
    python_path = detect_python()

    # Step 2: Configure Streamlit (suppress email)
    setup_streamlit_config()

    # Step 3: Install dependencies
    install_dependencies(python_path)

    # Step 4: Verify key imports
    print_step("正在验证关键组件...", 5)
    for mod_name, mod_desc in [
        ('streamlit', '界面框架'),
        ('numpy', '数值计算'),
        ('pandas', '数据处理'),
        ('matplotlib', '图表绘制'),
        ('sklearn', '机器学习工具'),
    ]:
        try:
            result = subprocess.run(
                [python_path, '-c', f'import {mod_name}'],
                capture_output=True, text=True, timeout=30
            )
            if result.returncode == 0:
                print(f"    ✅ {mod_desc} ({mod_name})")
            else:
                print(f"    ⚠️ {mod_desc} ({mod_name}) — 可能缺少")
        except Exception:
            print(f"    ⚠️ {mod_desc} ({mod_name}) — 验证失败")

    # Step 6: Check TensorFlow separately
    try:
        result = subprocess.run(
            [python_path, '-c', 'import tensorflow; print(tensorflow.__version__)'],
            capture_output=True, text=True, timeout=30
        )
        if result.returncode == 0:
            tf_ver = result.stdout.strip()
            print(f"    ✅ 深度学习框架 (TensorFlow {tf_ver})")
        else:
            print(f"    ⚠️ 深度学习框架 — 训练功能可能不可用")
    except Exception:
        print(f"    ⚠️ 深度学习框架 — 验证失败")

    # Step 7: Launch app
    app_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app.py')

    if not os.path.isfile(app_path):
        print(f"\n  ❌ 未找到应用主文件: {app_path}")
        input("按回车键退出...")
        sys.exit(1)

    print_step("所有准备工作已完成，准备启动！", 6)
    time.sleep(1)

    launch_streamlit(python_path, app_path)


if __name__ == '__main__':
    main()
