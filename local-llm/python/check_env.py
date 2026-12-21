"""Read-only host checks; no driver/toolkit modifications."""
import json, os, platform, shutil, subprocess, sys
from pathlib import Path

def run(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=30)
        return {"ok": p.returncode == 0, "output": (p.stdout + p.stderr).strip()}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"ok": False, "output": str(e)}

def main():
    state = Path(sys.argv[1]); state.mkdir(parents=True, exist_ok=True)
    gpu = run(['nvidia-smi', '--query-gpu=name,compute_cap,memory.total,memory.free,driver_version', '--format=csv,noheader,nounits'])
    report = {"os": platform.platform(), "ubuntu": Path('/etc/os-release').read_text(),
              "gpu": gpu, "nvidia_smi": run(['nvidia-smi']),
              "host_cuda": run(['nvcc', '--version']),
              "docker": run(['docker', 'info', '--format', '{{json .Runtimes}}']),
              "disk_free_gib": round(shutil.disk_usage(state).free / 2**30, 2),
              "ram_gib": round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30, 2)}
    # Container provides CUDA 12.8; host nvcc is informational only.
    issues = []
    selected = int(sys.argv[2]) if len(sys.argv)>2 else 0
    rows = [r.split(',') for r in gpu['output'].splitlines()] if gpu['ok'] else []
    if not any(len(r) >= 5 and 'V100' in r[0] and r[1].strip() == '7.0' and float(r[2]) >= 31000 for r in rows[selected:selected+1]):
        issues.append('V100 32GB / Compute Capability 7.0を確認できません')
    if rows and selected < len(rows) and len(rows[selected]) >= 5:
        version = tuple(int(x) for x in rows[selected][4].strip().split('.')[:2])
        if version < (570,26): issues.append('CUDA 12.8向けにLinuxドライバ570.26以上を推奨・本構成の基準とします')
    if not report['docker']['ok']: issues.append('Docker daemonへのアクセス不可')
    if report['disk_free_gib'] < 65: issues.append('空き容量65GiB以上を推奨（ビルド領域を含む）')
    if report['ram_gib'] < 32: issues.append('ホストRAM 32GiB以上を推奨。BUILD_JOBS=1も検討')
    report['issues'] = issues
    (state / 'logs' / 'environment.json').parent.mkdir(exist_ok=True)
    (state / 'logs' / 'environment.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return bool(issues)
if __name__ == '__main__': sys.exit(main())
