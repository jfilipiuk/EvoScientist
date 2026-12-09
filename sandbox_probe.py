#!/usr/bin/env python3
"""Sandbox probe for WSL (issue #867, items D10 and D2-like facts). Standard library only.

Run inside a WSL distro, from a folder on the Linux filesystem (for example your home folder):

    python3 wsl_probe.py                       # the checks
    python3 wsl_probe.py --win /mnt/c/Users/Public   # also test a workspace on a Windows drive

It creates a folder `evo867-probe` next to itself (and under the --win folder if given) and removes it
at the end. It changes nothing else. Paste the whole output back.
"""

import ctypes
import os
import sys

SYS_CREATE, SYS_ADD, SYS_RESTRICT = 444, 445, 446  # same numbers on x86_64 and arm64
WRITE_FILE, REMOVE_DIR, REMOVE_FILE = 1 << 1, 1 << 4, 1 << 5
MAKE_ALL = sum(1 << n for n in range(6, 13))
REFER, TRUNCATE = 1 << 13, 1 << 14


def _sc(*args):
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    rv = libc.syscall(*args)
    if rv < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return rv


def landlock_abi():
    return _sc(ctypes.c_long(SYS_CREATE), None, ctypes.c_size_t(0), ctypes.c_uint32(1))


class PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def launcher(argv):
    """--launcher [--rw DIR]... [--wf FILE]... -- command...   (the Landlock launcher of #887's shape)"""
    rw, wf = [], []
    while argv:
        a = argv.pop(0)
        if a == "--":
            break
        (rw if a == "--rw" else wf).append(argv.pop(0))
    abi = landlock_abi()
    handled = WRITE_FILE | REMOVE_DIR | REMOVE_FILE | MAKE_ALL
    if abi >= 2:
        handled |= REFER
    if abi >= 3:
        handled |= TRUNCATE
    attr = ctypes.c_uint64(handled)
    ruleset = _sc(
        ctypes.c_long(SYS_CREATE),
        ctypes.byref(attr),
        ctypes.c_size_t(8),
        ctypes.c_uint32(0),
    )
    for path, rights in [(p, handled) for p in rw] + [
        (p, handled & (WRITE_FILE | TRUNCATE)) for p in wf
    ]:
        try:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            rule = PathBeneath(rights, fd)
            _sc(
                ctypes.c_long(SYS_ADD),
                ctypes.c_int(ruleset),
                ctypes.c_int(1),
                ctypes.byref(rule),
                ctypes.c_uint32(0),
            )
            os.close(fd)
        except OSError as exc:
            print(f"launcher: cannot grant {path}: {exc}", file=sys.stderr)
    ctypes.CDLL(None).prctl(38, 1, 0, 0, 0)
    _sc(ctypes.c_long(SYS_RESTRICT), ctypes.c_int(ruleset), ctypes.c_uint32(0))
    os.execvp(argv[0], argv)


if (
    len(sys.argv) > 1 and sys.argv[1] == "--launcher"
):  # before the heavier imports, so the timing is the launcher's own
    launcher(sys.argv[2:])

import platform  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError as exc:
        return f"<{exc.strerror}>"


def sh(argv, **kw):
    try:
        p = subprocess.run(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
            **kw,
        )
        return p.returncode, p.stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -999, f"<{type(exc).__name__}: {exc}>"


def show(label, rc, out):
    print(f"[{label}] rc={rc}\n      " + out.replace("\n", " | ")[:600])


def inner(ws, outside):
    return (
        f"if echo x > {ws}/in.txt 2>/dev/null; then echo inside=written; else echo inside=REFUSED; fi; "
        f"if echo x > {outside}/out.txt 2>/dev/null; then echo outside=WRITTEN; else echo outside=refused; fi; "
        f"echo x > {outside}/out.txt; "
        "if echo probe > /proc/self/comm 2>/dev/null; then echo proc-comm=written; else echo proc-comm=REFUSED; fi; "
        "echo x > /dev/null && echo devnull=ok; echo shell-pid=$$"
    )


def bwrap_args(bwrap, ws, proc=True):
    a = [bwrap, "--ro-bind", "/", "/", "--dev", "/dev"]
    if proc:
        a += ["--bind", "/proc", "/proc"]
    return [
        *a,
        "--bind",
        "/dev/shm",
        "/dev/shm",
        "--bind",
        ws,
        ws,
        "--unshare-user",
        "--cap-drop",
        "ALL",
        "--chdir",
        ws,
    ]


def timing(argv, n=30):
    best = None
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(n):
            subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        d = (time.perf_counter() - t) / n * 1000
        best = d if best is None else min(best, d)
    return f"{best:.1f} ms"


def one_place(tag, base, bwrap, abi):
    ws, outside = os.path.join(base, "ws"), os.path.join(base, "outside")
    os.makedirs(ws, exist_ok=True)
    os.makedirs(outside, exist_ok=True)
    _, out = sh(["stat", "-f", "-c", "%T", base])
    print(f"\n===== {tag}: {base} (filesystem: {out}) =====")
    show("no sandbox (control)", *sh(["/bin/sh", "-c", inner(ws, outside)]))
    if bwrap:
        r, w = os.pipe()
        p = subprocess.Popen(
            [
                *bwrap_args(bwrap, ws),
                "--info-fd",
                str(w),
                "--",
                "/bin/sh",
                "-c",
                inner(ws, outside),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            pass_fds=[w],
        )
        os.close(w)
        out, _ = p.communicate(timeout=60)
        info = os.read(r, 4096).decode().replace("\n", "").replace(" ", "")
        os.close(r)
        show(
            "bubblewrap, #882 arguments + writable /proc",
            p.returncode,
            out.strip() + f" | info-fd={info} popen-pid={p.pid}",
        )
        show(
            "bubblewrap, shell killed by SIGTERM (expect 143)",
            *sh([*bwrap_args(bwrap, ws), "--", "/bin/sh", "-c", "kill -TERM $$"]),
        )
    if abi:
        me = os.path.abspath(__file__)
        ll = [
            sys.executable,
            "-I",
            "-S",
            me,
            "--launcher",
            "--rw",
            ws,
            "--wf",
            "/dev/null",
            "--wf",
            "/proc",
            "--",
        ]
        show(
            "Landlock, #887 grants + /proc",
            *sh([*ll, "/bin/sh", "-c", inner(ws, outside)]),
        )
        p = subprocess.Popen([*ll, "/bin/sh", "-c", "kill -TERM $$"])
        show("Landlock, shell killed by SIGTERM (expect -15)", p.wait(), "")
    shutil.rmtree(base, ignore_errors=True)


def main():
    win = sys.argv[sys.argv.index("--win") + 1] if "--win" in sys.argv else None

    rel = platform.release()
    print(
        "kernel:",
        rel,
        "| machine:",
        platform.machine(),
        "| python:",
        platform.python_version(),
    )
    print("/proc/version:", read("/proc/version")[:160])
    print(
        "os-release:",
        next(
            (
                line
                for line in read("/etc/os-release").splitlines()
                if line.startswith("PRETTY_NAME")
            ),
            "?",
        ),
    )
    guess = (
        "WSL2"
        if "microsoft-standard" in rel.lower()
        else ("WSL1" if "microsoft" in rel.lower() else "not WSL?")
    )
    print(
        "WSL guess from the kernel name:",
        guess,
        "| WSL_DISTRO_NAME set:",
        "WSL_DISTRO_NAME" in os.environ,
        "| WSL_INTEROP set:",
        "WSL_INTEROP" in os.environ,
    )
    print(
        "/proc/sys/fs/binfmt_misc/WSLInterop:",
        "exists"
        if os.path.exists("/proc/sys/fs/binfmt_misc/WSLInterop")
        else "missing",
        "| /run/WSL:",
        "exists" if os.path.exists("/run/WSL") else "missing",
    )
    print(
        "uid:",
        os.getuid(),
        "| /bin/sh ->",
        os.path.realpath("/bin/sh"),
        "| init (pid 1):",
        read("/proc/1/comm"),
    )
    for f in (
        "/proc/sys/kernel/apparmor_restrict_unprivileged_userns",
        "/proc/sys/kernel/unprivileged_userns_clone",
        "/proc/sys/user/max_user_namespaces",
        "/proc/sys/kernel/yama/ptrace_scope",
        "/sys/kernel/security/lsm",
    ):
        print(f"{f}: {read(f)}")
    print(
        "/.dockerenv:",
        os.path.exists("/.dockerenv"),
        "| /run/.containerenv:",
        os.path.exists("/run/.containerenv"),
    )
    try:
        abi = landlock_abi()
        print("Landlock ABI:", abi)
    except OSError as exc:
        abi = 0
        print("Landlock: NOT available:", exc)
    bwrap = shutil.which("bwrap")
    if bwrap:
        print("bwrap:", bwrap, "|", sh([bwrap, "--version"])[1])
        rc, out = sh(
            [bwrap, "--ro-bind", "/", "/", "--unshare-user", "--", "/bin/true"]
        )
        print(f"bwrap start probe: rc={rc} {out[:300]}")
        if rc != 0:
            bwrap = None
    else:
        print(
            "bwrap: not installed (install with: sudo apt install bubblewrap, then run again)"
        )
    print(
        "GPU nodes:",
        sorted(n for n in os.listdir("/dev") if n.startswith(("nvidia", "dxg", "kfd")))
        or "none",
    )

    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evo867-probe")
    one_place("Linux filesystem", here, bwrap, abi)
    if win:
        one_place("Windows drive", os.path.join(win, "evo867-probe"), bwrap, abi)

    print("\n===== overhead per command =====")
    print("plain /bin/sh -c true:", timing(["/bin/sh", "-c", "true"]))
    tmp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evo867-probe-t")
    os.makedirs(tmp, exist_ok=True)
    if bwrap:
        print(
            "bubblewrap:",
            timing([*bwrap_args(bwrap, tmp), "--", "/bin/sh", "-c", "true"]),
        )
    if abi:
        print(
            "Landlock launcher:",
            timing(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    os.path.abspath(__file__),
                    "--launcher",
                    "--rw",
                    tmp,
                    "--wf",
                    "/dev/null",
                    "--",
                    "/bin/sh",
                    "-c",
                    "true",
                ]
            ),
        )
    shutil.rmtree(tmp, ignore_errors=True)
    print("done")


signal.signal(signal.SIGPIPE, signal.SIG_DFL)
main()
