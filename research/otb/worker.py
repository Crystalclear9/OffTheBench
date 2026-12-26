"""Linux x86-64 worker. Install kernel restrictions before loading the submitted program."""

import ctypes as c
import errno
import json
import os
import re
import resource
import sys
import time
from pathlib import Path

libc = c.CDLL(None, use_errno=True)


def checked(result):
    if result < 0:
        raise OSError(c.get_errno(), "sandbox setup")
    return result


def isolate_files(work, data):
    # Landlock ABI 3 handles file creation, modification, traversal and truncation.
    create, add, restrict = 444, 445, 446
    read, listing = 1 << 2, 1 << 3
    mask = c.c_uint64((1 << 15) - 1)
    rules = checked(libc.syscall(create, c.byref(mask), 8, 0))

    class Beneath(c.Structure):
        _pack_ = 1
        _fields_ = [("allowed", c.c_uint64), ("parent", c.c_int)]

    for path in (
        work,
        work / "scratch",
        data,
        sys.prefix,
        "/usr/lib",
        "/usr/share",
        "/etc/fonts",
        "/dev/urandom",
        "/dev/null",
    ):
        fd = os.open(path, os.O_PATH)
        access = read | listing if os.path.isdir(path) else read
        if path == work / "scratch":
            # Private caches may create files, but no devices, links or executables.
            access |= sum(1 << i for i in (1, 4, 5, 7, 8, 14))
        rule = Beneath(access, fd)
        checked(libc.syscall(add, rules, 1, c.byref(rule), 0))
        os.close(fd)
    checked(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
    checked(libc.syscall(restrict, rules, 0))
    os.close(rules)


def isolate_syscalls():
    # Keep numerical computing and ordinary file reads. No process creation or IPC.
    lib = c.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = c.c_void_p
    policy = c.c_void_p(lib.seccomp_init(0x50000 | errno.EPERM))
    allowed = """
      read readv pread64 write writev pwrite64 close openat fstat newfstatat statx
      stat lstat access faccessat faccessat2 getdents64 fcntl lseek readlink readlinkat
      getcwd chdir dup dup2 dup3 ftruncate fsync flock mkdir mkdirat unlink unlinkat rmdir
      mmap mprotect mremap munmap brk madvise getrandom futex sched_yield
      clock_gettime clock_getres gettimeofday time times clock_nanosleep nanosleep
      getpid gettid getppid getuid getgid geteuid getegid getrusage sched_getaffinity
      uname sysinfo rt_sigaction rt_sigprocmask sigaltstack rt_sigreturn
      restart_syscall exit exit_group set_robust_list rseq
    """
    for name in allowed.split():
        number = lib.seccomp_syscall_resolve_name(name.encode())
        checked(lib.seccomp_rule_add(policy, 0x7FFF0000, number, 0))
    # glibc falls back to clone when clone3 is unavailable. Only allow the
    # exact Linux x86-64 pthread flags, including shared VM and thread group.
    class ArgCmp(c.Structure):
        _fields_ = [("arg", c.c_uint), ("op", c.c_int), ("a", c.c_uint64), ("b", c.c_uint64)]

    pthread_flags = ArgCmp(0, 4, 0x003D0F00, 0)  # SCMP_CMP_EQ on clone's flags
    clone = lib.seccomp_syscall_resolve_name(b"clone")
    clone3 = lib.seccomp_syscall_resolve_name(b"clone3")
    checked(lib.seccomp_rule_add_array(policy, 0x7FFF0000, clone, 1, c.byref(pthread_flags)))
    checked(lib.seccomp_rule_add(policy, 0x50000 | errno.ENOSYS, clone3, 0))
    checked(lib.seccomp_load(policy))
    lib.seccomp_release(policy)


def json_value(value):
    # NumPy scalars and row indices expose their native Python representation.
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Use a JSON value for {type(value).__name__}")


def metric_names(value):
    """JSON's default encoder handles NumPy values but never sees mapping keys."""
    if isinstance(value, dict):
        names = {str(k): metric_names(v) for k, v in value.items()}
        if len(names) != len(value):
            raise ValueError("Give each metric a unique text name")
        return names
    if isinstance(value, (list, tuple)):
        return [metric_names(item) for item in value]
    return value


def write_tables(table, tables, export):
    from pandas import RangeIndex

    single = Path(os.environ["OTB_OUTPUT_FILE"])
    # Legacy scripts sometimes created a directory at OTB_OUTPUT.
    directory = single if single.is_dir() else Path(os.environ["OTB_OUTPUT_DIR"])
    if tables is not None:
        if table is not None:
            raise ValueError("Use either table=df or tables={...}")
        if not isinstance(tables, dict) or not tables:
            raise TypeError('Use a nonempty mapping such as tables={"rows": df}')
        targets = {}
        for name, frame in tables.items():
            if not isinstance(name, str) or not re.fullmatch(r"[\w.-]+", name):
                raise ValueError("Use plain table names without spaces or paths")
            path = directory / (name if name.endswith(".csv") else name + ".csv")
            if path in targets:
                raise ValueError(f"Duplicate table filename: {path.name}")
            targets[path] = frame
        kind = "files"
    elif single.is_dir() or any(directory.iterdir()) or export == "files":
        targets, kind = {directory / "table.csv": table}, "files"
    else:
        targets, kind = {single: table}, "csv"
    if export is not None and export != kind:
        raise ValueError("Omit export when passing table or tables")
    for path, frame in targets.items():
        if path.exists():
            raise ValueError(f"Table would overwrite {path.name}. Choose a different filename")
        # Only the default row counter can be reconstructed without the CSV.
        index = frame.index
        default = isinstance(index, RangeIndex) and index.name is None and index.equals(RangeIndex(len(frame)))
        frame.to_csv(path, index=not default)
    return kind


def report(metrics, *, table=None, tables=None, plot=None, export=None, public_rows=None):
    """Write one result per experiment. Regular print calls remain a lab log."""
    if not isinstance(metrics, dict):
        raise TypeError('report expects a metrics dict first. Pass a DataFrame via report({"n": len(df)}, table=df)')
    output_path = Path("scratch/report.json")
    if output_path.exists():
        raise ValueError("Call report once. Combine metrics in one dict and DataFrames in tables={...}")
    result = {"metrics": metric_names(metrics)}
    if plot is not None:
        result["plot"] = plot
    if table is not None or tables is not None:
        export = write_tables(table, tables, export)
    if export is not None:
        result["export"] = export
    if public_rows is not None:
        result["public_rows"] = public_rows
    with output_path.open("x") as output:
        json.dump(result, output, default=json_value)


def main():
    work = Path.cwd()
    os.sched_setaffinity(0, map(int, os.environ.pop("OTB_CPUS").split(",")))
    for key, limit in [
        (resource.RLIMIT_AS, int(os.environ["OTB_MEMORY_GIB"]) << 30),
        (resource.RLIMIT_FSIZE, int(os.environ["OTB_EXPORT_BYTES"])),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_NOFILE, 64),
    ]:
        resource.setrlimit(key, (limit, limit))
    isolate_files(work, os.environ["OTB_DATA"])
    isolate_syscalls()
    ready = int(os.environ.pop("OTB_READY_FD"))
    os.write(ready, str(time.monotonic()).encode())
    os.close(ready)
    exec(
        compile((work / "experiment.py").read_bytes(), "experiment.py", "exec"),
        {"__name__": "__main__", "__file__": "experiment.py", "report": report,
         "artifacts": json.loads((work / "artifacts.json").read_text())},
    )


if __name__ == "__main__":
    main()
