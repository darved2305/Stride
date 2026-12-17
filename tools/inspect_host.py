import argparse
import json
import platform
import shutil
import subprocess
from pathlib import Path

DEVELOPER_TOOLS = {
    "clang": ["clang", "--version"],
    "cmake": ["cmake", "--version"],
    "git": ["git", "--version"],
    "xcodebuild": ["xcodebuild", "-version"],
    "metal": ["xcrun", "--find", "metal"],
    "xctrace": ["xcrun", "--find", "xctrace"],
}


def run(command: list[str]) -> str | None:
    if shutil.which(command[0]) is None:
        return None
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def sysctl(name: str) -> str | None:
    return run(["sysctl", "-n", name])


def sysctl_number(name: str) -> int | None:
    value = sysctl(name)
    return int(value) if value is not None and value.isdigit() else None


def core_groups() -> list[dict]:
    groups = []
    for level in range(int(sysctl("hw.nperflevels") or 0)):
        prefix = f"hw.perflevel{level}"
        groups.append(
            {
                "name": sysctl(f"{prefix}.name"),
                "cores": int(sysctl(f"{prefix}.physicalcpu")),
                "l2_cache_bytes": int(sysctl(f"{prefix}.l2cachesize")),
            }
        )
    return groups


def low_power_mode() -> bool | None:
    for line in (run(["pmset", "-g"]) or "").splitlines():
        fields = line.split()
        if fields and fields[0] == "lowpowermode":
            return fields[1] == "1"
    return None


def power_source() -> str | None:
    lines = (run(["pmset", "-g", "batt"]) or "").splitlines()
    return lines[0].split("'")[1] if lines and "'" in lines[0] else None


def first_line(text: str | None) -> str | None:
    return text.splitlines()[0] if text else None


def host_manifest() -> dict:
    return {
        "system": platform.system(),
        "os_version": run(["sw_vers", "-productVersion"]),
        "os_build": run(["sw_vers", "-buildVersion"]),
        "architecture": platform.machine(),
        "chip": sysctl("machdep.cpu.brand_string"),
        "memory_bytes": sysctl_number("hw.memsize"),
        "page_bytes": sysctl_number("hw.pagesize"),
        "core_groups": core_groups(),
        "low_power_mode": low_power_mode(),
        "power_source": power_source(),
        "swap": sysctl("vm.swapusage"),
        "memory_free": (run(["memory_pressure", "-Q"]) or "").rpartition(": ")[2],
        "disk_free_bytes": shutil.disk_usage("/").free,
        "developer_tools": {
            name: first_line(run(command)) for name, command in DEVELOPER_TOOLS.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    with arguments.out.open("x", encoding="utf-8") as file:
        json.dump(host_manifest(), file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
